from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import torch
from torch.utils.data import DataLoader, TensorDataset

THIS_DIR = Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parent.parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from profiling import PerformanceTracker

try:
    from .net import FraudSNNMLP, SNNTrainer
    from .train_config import DEFAULT_CONFIG_PATH, load_config
except ImportError:
    from net import FraudSNNMLP, SNNTrainer
    from train_config import DEFAULT_CONFIG_PATH, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SNN on spike train dataset and evaluate"
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to SNN training config JSON.",
    )
    parser.add_argument(
        "--disable-performance-logging",
        action="store_true",
        help="Disable runtime performance sampling/logging.",
    )
    parser.add_argument(
        "--perf-sampling-interval-seconds",
        type=float,
        default=1.0,
        help="Sampling interval for runtime performance metrics.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help=(
            "Training device: 'cuda', 'cuda:N', or 'cpu'. "
            "Default is 'cuda' and falls back to CPU if CUDA is unavailable."
        ),
    )
    return parser.parse_args()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_cpu_runtime(
    cpu_num_threads: int,
    cpu_reserve_cores: int,
    num_workers: int,
) -> tuple[int, int]:
    total_cores = os.cpu_count() or 1
    usable_cores = max(1, total_cores - max(0, cpu_reserve_cores))

    threads = int(cpu_num_threads) if int(cpu_num_threads) > 0 else usable_cores
    threads = max(1, min(threads, total_cores))
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(max(1, min(4, threads)))

    # Default to single-process data loading for robustness in constrained envs.
    workers = num_workers if num_workers > 0 else 0
    return threads, workers


def _load_split_file(split_dir: Path, split_name: str, suffixes: list[str]) -> Path:
    candidates: list[Path] = []
    for suffix in suffixes:
        candidates.append(split_dir / f"{split_name}{suffix}")

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Could not find required file in {split_dir}. Tried: {[p.name for p in candidates]}"
    )


def _load_split_tensors(split_dir: Path) -> tuple[torch.Tensor, torch.Tensor, str]:
    split_name = split_dir.name

    spikes_path = _load_split_file(
        split_dir, split_name, suffixes=["-spikes.pt", "_spikes.pt"]
    )
    labels_path = _load_split_file(
        split_dir, split_name, suffixes=["-labels.pt", "_labels.pt"]
    )

    spikes = torch.load(spikes_path, map_location="cpu")
    labels = torch.load(labels_path, map_location="cpu")

    if spikes.ndim != 3:
        raise ValueError(
            f"Expected spikes tensor [T, B, F], got shape {tuple(spikes.shape)}"
        )
    if labels.ndim != 1:
        labels = labels.view(-1)

    if spikes.shape[1] != labels.shape[0]:
        raise ValueError(
            f"Sample mismatch: spikes batch dim={spikes.shape[1]}, labels={labels.shape[0]}"
        )

    return spikes, labels.long(), split_name


class LoaderBuildResult(NamedTuple):
    loader: DataLoader
    dataset_on_device: bool


class EarlyStoppingState(NamedTuple):
    best_value: float
    best_epoch: int
    bad_epochs: int
    stopped: bool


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
    train_spikes: torch.Tensor,
    train_labels: torch.Tensor,
    valid_spikes: torch.Tensor,
    valid_labels: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    if device.type != "cuda":
        return train_spikes, train_labels, valid_spikes, valid_labels, False

    free_mem, _ = torch.cuda.mem_get_info(device)
    dataset_bytes = sum(
        _tensor_nbytes(tensor)
        for tensor in (train_spikes, train_labels, valid_spikes, valid_labels)
    )
    cache_budget = int(free_mem * 0.7)
    if dataset_bytes > cache_budget:
        print(
            "Dataset cache: staying on CPU "
            f"(dataset={_format_gib(dataset_bytes)}, free_vram={_format_gib(free_mem)})"
        )
        return train_spikes, train_labels, valid_spikes, valid_labels, False

    print(
        "Dataset cache: moving train/valid tensors to GPU "
        f"(dataset={_format_gib(dataset_bytes)}, free_vram={_format_gib(free_mem)})"
    )
    return (
        train_spikes.to(device, non_blocking=True),
        train_labels.to(device, non_blocking=True),
        valid_spikes.to(device, non_blocking=True),
        valid_labels.to(device, non_blocking=True),
        True,
    )


def _label_distribution(labels: torch.Tensor) -> tuple[int, int, float]:
    labels = labels.view(-1)
    total = int(labels.numel())
    pos = int((labels == 1).sum().item())
    neg = total - pos
    pos_rate = (pos / total) if total > 0 else 0.0
    return neg, pos, pos_rate


def _build_loader(
    spikes_tbf: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
) -> LoaderBuildResult:
    # Convert to [B, T, F] for TensorDataset/DataLoader.
    spikes_btf = spikes_tbf.permute(1, 0, 2).contiguous().to(torch.float32)
    ds = TensorDataset(spikes_btf, labels)
    dataset_on_device = spikes_btf.device.type == "cuda"
    use_cuda = device.type == "cuda"
    effective_workers = 0 if dataset_on_device else num_workers
    loader_kwargs: dict[str, object] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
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


def _update_early_stopping(
    *,
    enabled: bool,
    metric_name: str,
    metric_value: float,
    epoch: int,
    best_value: float,
    best_epoch: int,
    bad_epochs: int,
    patience: int,
    min_delta: float,
) -> EarlyStoppingState:
    if not enabled:
        return EarlyStoppingState(best_value, best_epoch, bad_epochs, False)

    if metric_name != "pr_auc":
        raise ValueError(f"Unsupported early stopping metric: {metric_name}")

    improved = metric_value > (best_value + min_delta)
    if improved:
        return EarlyStoppingState(metric_value, epoch, 0, False)

    next_bad_epochs = bad_epochs + 1
    stopped = next_bad_epochs >= patience if patience > 0 else True
    return EarlyStoppingState(
        best_value=best_value,
        best_epoch=best_epoch,
        bad_epochs=next_bad_epochs,
        stopped=stopped,
    )


def _create_run_output_dir(output_root: Path) -> tuple[str, Path]:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_output_dir = output_root / run_id
    suffix = 1
    while run_output_dir.exists():
        run_output_dir = output_root / f"{run_id}_{suffix}"
        suffix += 1
    run_output_dir.mkdir(parents=True, exist_ok=False)
    return run_output_dir.name, run_output_dir


def _format_metric_for_path(metric_value: float) -> str:
    if not _is_finite_metric(metric_value):
        return "na"
    formatted = f"{metric_value:.6f}".rstrip("0").rstrip(".")
    return formatted if formatted else "0"


def _is_finite_metric(metric_value: float) -> bool:
    return (
        metric_value != float("inf")
        and metric_value != float("-inf")
        and metric_value == metric_value
    )


def _finalize_run_output_dir(
    output_root: Path,
    run_output_dir: Path,
    metric_value: float,
) -> Path:
    metric_suffix = _format_metric_for_path(metric_value)
    base_name = f"{run_output_dir.name}_{metric_suffix}"
    final_output_dir = output_root / base_name
    suffix = 1
    while final_output_dir.exists():
        final_output_dir = output_root / f"{base_name}_{suffix}"
        suffix += 1
    run_output_dir.rename(final_output_dir)
    return final_output_dir


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))
    performance_tracker = PerformanceTracker(
        sample_interval_seconds=args.perf_sampling_interval_seconds,
        enable_gpu_sampling=True,
    )
    if args.disable_performance_logging:
        print("Performance logging: disabled")
    else:
        performance_tracker.start()
        print(
            "Performance logging: enabled "
            f"(sampling every {args.perf_sampling_interval_seconds:.2f}s)"
        )
    _set_seed(cfg.seed)
    cpu_threads, data_workers = _configure_cpu_runtime(
        cpu_num_threads=cfg.cpu_num_threads,
        cpu_reserve_cores=cfg.cpu_reserve_cores,
        num_workers=cfg.num_workers,
    )

    train_dir = Path(cfg.train_data)
    valid_dir = Path(cfg.validation_data)
    output_root = Path(cfg.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    run_id, output_dir = _create_run_output_dir(output_root)
    print(f"Run output directory: {output_dir}")

    train_spikes, train_labels, train_name = _load_split_tensors(train_dir)
    valid_spikes, valid_labels, valid_name = _load_split_tensors(valid_dir)

    input_size = int(train_spikes.shape[2])
    device = _resolve_device(args.device)
    if device.type == "cuda":
        _configure_cuda_runtime(device)
        gpu_name = torch.cuda.get_device_name(device)
        print(f"Using CUDA device: {device} ({gpu_name})")
    else:
        print("Using CPU device")

    (
        train_spikes,
        train_labels,
        valid_spikes,
        valid_labels,
        dataset_cached_on_device,
    ) = _maybe_cache_dataset_on_device(
        train_spikes=train_spikes,
        train_labels=train_labels,
        valid_spikes=valid_spikes,
        valid_labels=valid_labels,
        device=device,
    )

    class_weights = torch.tensor(cfg.class_weights, dtype=torch.float32)
    if class_weights.numel() != 2:
        raise ValueError(
            f"class_weights must have length 2 for binary classification, got {cfg.class_weights}"
        )

    model = FraudSNNMLP(
        input_size=input_size,
        hidden_size_1=cfg.hidden_size_1,
        hidden_size_2=cfg.hidden_size_2,
        num_classes=2,
        beta=cfg.beta,
    )
    trainer = SNNTrainer(
        model=model,
        device=device,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        class_weights=class_weights,
    )

    _, _, train_pos_rate = _label_distribution(train_labels)
    _, _, valid_pos_rate = _label_distribution(valid_labels)
    print(f"Loaded config: {args.config}")
    print(
        f"CPU runtime: torch_threads={cpu_threads} dataloader_workers={data_workers} "
        f"(reserve_cores={cfg.cpu_reserve_cores})"
    )
    print(
        f"Class weights [0,1]: {cfg.class_weights} | "
        f"Train pos_rate={train_pos_rate:.4%} | Valid pos_rate={valid_pos_rate:.4%}"
    )

    train_loader_result = _build_loader(
        spikes_tbf=train_spikes,
        labels=train_labels,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=data_workers,
        device=device,
    )
    valid_loader_result = _build_loader(
        spikes_tbf=valid_spikes,
        labels=valid_labels,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=data_workers,
        device=device,
    )
    train_loader = train_loader_result.loader
    valid_loader = valid_loader_result.loader

    if device.type == "cuda":
        loader_mode = (
            "gpu-resident dataset"
            if (
                dataset_cached_on_device
                and train_loader_result.dataset_on_device
                and valid_loader_result.dataset_on_device
            )
            else "cpu dataset + pinned-memory copies"
        )
        print(
            "CUDA pipeline: "
            f"{loader_mode} | batch_size={cfg.batch_size} "
            f"| train_workers={train_loader.num_workers} valid_workers={valid_loader.num_workers}"
        )

    history: list[dict[str, float | int]] = []
    best_val_pr_auc = float("-inf")
    best_val_loss_at_best_pr = float("inf")
    best_path = output_dir / "best_model.pt"
    early_stop_best_metric = float("-inf")
    early_stop_best_epoch = 0
    early_stop_bad_epochs = 0
    stopped_early = False
    stopped_epoch: int | None = None

    if cfg.early_stopping_enabled:
        print(
            "Early stopping: enabled "
            f"(metric={cfg.early_stopping_metric}, patience={cfg.early_stopping_patience}, "
            f"min_delta={cfg.early_stopping_min_delta})"
        )
    else:
        print("Early stopping: disabled")

    start = time.time()
    if not args.disable_performance_logging:
        performance_tracker.mark_phase_start("train_loop")
    for epoch in range(1, cfg.epochs + 1):
        train_stats = trainer.train_epoch_with_metrics(train_loader)
        val_stats = trainer.evaluate_detailed(valid_loader)

        row = {
            "epoch": epoch,
            "train_loss": train_stats.loss,
            "train_pr_auc": train_stats.pr_auc,
            "train_recall": train_stats.recall,
            "train_false_positive_rate": train_stats.false_positive_rate,
            "val_loss": val_stats.loss,
            "val_pr_auc": val_stats.pr_auc,
            "val_recall": val_stats.recall,
            "val_false_positive_rate": val_stats.false_positive_rate,
        }
        history.append(row)

        is_better_pr = val_stats.pr_auc > best_val_pr_auc
        tie_breaker_loss = (
            abs(val_stats.pr_auc - best_val_pr_auc) < 1e-12
            and val_stats.loss < best_val_loss_at_best_pr
        )
        if is_better_pr or tie_breaker_loss:
            best_val_pr_auc = val_stats.pr_auc
            best_val_loss_at_best_pr = val_stats.loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_size": input_size,
                    "hidden_size_1": cfg.hidden_size_1,
                    "hidden_size_2": cfg.hidden_size_2,
                    "beta": cfg.beta,
                    "class_weights": cfg.class_weights,
                    "epoch": epoch,
                    "val_pr_auc": val_stats.pr_auc,
                    "val_loss": val_stats.loss,
                },
                best_path,
            )

        early_stopping_state = _update_early_stopping(
            enabled=cfg.early_stopping_enabled,
            metric_name=cfg.early_stopping_metric,
            metric_value=val_stats.pr_auc,
            epoch=epoch,
            best_value=early_stop_best_metric,
            best_epoch=early_stop_best_epoch,
            bad_epochs=early_stop_bad_epochs,
            patience=cfg.early_stopping_patience,
            min_delta=cfg.early_stopping_min_delta,
        )
        early_stop_best_metric = early_stopping_state.best_value
        early_stop_best_epoch = early_stopping_state.best_epoch
        early_stop_bad_epochs = early_stopping_state.bad_epochs

        print(
            f"Epoch {epoch:03d}/{cfg.epochs} | "
            f"train_loss={train_stats.loss:.5f} train_pr_auc={train_stats.pr_auc:.4f} "
            f"train_recall={train_stats.recall:.4f} "
            f"train_fpr={train_stats.false_positive_rate:.4f} | "
            f"val_loss={val_stats.loss:.5f} val_pr_auc={val_stats.pr_auc:.4f} "
            f"val_recall={val_stats.recall:.4f} "
            f"val_fpr={val_stats.false_positive_rate:.4f}"
        )

        if cfg.early_stopping_enabled:
            print(
                "Early stopping status: "
                f"best_{cfg.early_stopping_metric}={early_stop_best_metric:.4f} "
                f"at epoch {early_stop_best_epoch} | bad_epochs={early_stop_bad_epochs}/"
                f"{cfg.early_stopping_patience}"
            )
            if early_stopping_state.stopped:
                stopped_early = True
                stopped_epoch = epoch
                print(
                    "Early stopping triggered: "
                    f"validation {cfg.early_stopping_metric} did not improve by more than "
                    f"{cfg.early_stopping_min_delta} for {cfg.early_stopping_patience} epoch(s)."
                )
                break
    if not args.disable_performance_logging:
        performance_tracker.mark_phase_end("train_loop")

    elapsed_s = time.time() - start
    last = history[-1] if history else {}
    performance_path = output_dir / "performance.json"
    if not args.disable_performance_logging:
        performance_tracker.stop()
        performance_summary = performance_tracker.to_summary()
        performance_path.write_text(
            json.dumps(performance_summary, indent=2), encoding="utf-8"
        )
        gpu_util_avg = performance_summary["gpu_util_percent"]["avg"]
        gpu_util_avg_str = "n/a" if gpu_util_avg is None else f"{gpu_util_avg:.2f}%"
        print(
            "Performance summary: "
            f"total_wall_clock={performance_summary['wall_clock_seconds']['total_run']:.2f}s "
            f"train_loop={performance_summary['wall_clock_seconds']['phases'].get('train_loop', 0.0):.2f}s "
            f"cpu_total_avg={(performance_summary['cpu_percent_total']['avg'] or 0.0):.2f}% "
            f"gpu_util_avg={gpu_util_avg_str}"
        )

    summary = {
        "run_id": run_id,
        "train_split": train_name,
        "validation_split": valid_name,
        "device": str(device),
        "input_size": input_size,
        "best_val_pr_auc": best_val_pr_auc,
        "best_val_loss_at_best_pr_auc": best_val_loss_at_best_pr,
        "stopped_early": stopped_early,
        "stopped_epoch": stopped_epoch,
        "early_stopping": {
            "enabled": cfg.early_stopping_enabled,
            "metric": cfg.early_stopping_metric,
            "patience": cfg.early_stopping_patience,
            "min_delta": cfg.early_stopping_min_delta,
            "best_metric": (
                early_stop_best_metric if cfg.early_stopping_enabled else None
            ),
            "best_epoch": early_stop_best_epoch if cfg.early_stopping_enabled else None,
        },
        "elapsed_seconds": elapsed_s,
        "last_epoch": last,
        "config": asdict(cfg),
        "performance_file": None,
    }

    (output_dir / "metrics_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    output_dir = _finalize_run_output_dir(
        output_root=output_root,
        run_output_dir=output_dir,
        metric_value=best_val_pr_auc,
    )
    best_path = output_dir / "best_model.pt"
    performance_path = output_dir / "performance.json"
    summary["output_dir"] = str(output_dir)
    summary["performance_file"] = (
        str(performance_path) if not args.disable_performance_logging else None
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("=== Training complete ===")
    print(f"Run dir:    {output_dir}")
    print(f"Best model: {best_path}")
    print(f"History:    {output_dir / 'metrics_history.json'}")
    print(f"Summary:    {output_dir / 'summary.json'}")
    if not args.disable_performance_logging:
        print(f"Performance:{performance_path}")


if __name__ == "__main__":
    main()
