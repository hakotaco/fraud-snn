from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import torch

THIS_DIR = Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parent.parent.parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from profiling import PerformanceTracker
from training.evaluation import evaluate_binary_classifier
from training.snn.direct.common import DirectInputSNNEvaluator, build_loader, configure_cpu_runtime, configure_cuda_runtime, load_dense_split, maybe_cache_eval_on_device, resolve_device
from training.snn.net import FraudSNNMLP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate direct-input SNN on dense tabular encoded test data."
    )
    parser.add_argument(
        "--test-csv",
        default="data/tabular_encoded/test.csv",
        help="Path to tabular encoded test CSV.",
    )
    parser.add_argument(
        "--test-metadata-json",
        default="data/tabular_encoded/test.json",
        help="Path to metadata JSON containing encoded_feature_names.",
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to trained direct-input SNN checkpoint.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2048,
        help="Evaluation batch size.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Dataloader workers for evaluation.",
    )
    parser.add_argument(
        "--cpu-num-threads",
        type=int,
        default=0,
        help=(
            "Torch CPU thread count. Use 0 to auto-size to available cores "
            "minus --cpu-reserve-cores."
        ),
    )
    parser.add_argument(
        "--cpu-reserve-cores",
        type=int,
        default=1,
        help="CPU cores to leave unused when auto-sizing torch threads.",
    )
    parser.add_argument(
        "--target-column",
        default="",
        help="Override target column. Defaults to checkpoint value or label.",
    )
    parser.add_argument(
        "--sample-weight-column",
        default="",
        help="Override sample weight column. Defaults to checkpoint value or blank.",
    )
    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=0.5,
        help="Probability threshold used to classify class 1 from y_score.",
    )
    parser.add_argument(
        "--target-fpr",
        type=float,
        default=0.01,
        help="FPR target used for recall@FPR<=target reporting.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help=(
            "Evaluation device: 'cuda', 'cuda:N', or 'cpu'. "
            "Default is 'cpu' and falls back to CPU if CUDA is unavailable."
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
            "<model parent>/test_<device>."
        ),
    )
    return parser.parse_args()


def _synchronize_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _plot_confusion_matrix(tn: float, fp: float, fn: float, tp: float, out_path: Path) -> None:
    matrix = [[tn, fp], [fn, tp]]
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(matrix, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1], labels=["True 0", "True 1"])
    ax.set_title("Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center", color="black")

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
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.4f}", ha="center")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()

    test_csv = Path(args.test_csv)
    test_metadata_json = Path(args.test_metadata_json)
    model_path = Path(args.model_path)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else model_path.parent / f"test_{args.device}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    cpu_threads, data_workers = configure_cpu_runtime(
        cpu_num_threads=int(args.cpu_num_threads),
        cpu_reserve_cores=int(args.cpu_reserve_cores),
        num_workers=int(args.num_workers),
    )

    checkpoint = torch.load(model_path, map_location="cpu")
    target_column = str(
        args.target_column or checkpoint.get("target_column", "label")
    )
    sample_weight_column = str(
        args.sample_weight_column or checkpoint.get("sample_weight_column", "")
    )
    timesteps = int(checkpoint.get("timesteps", 20))
    feature_names_from_checkpoint = checkpoint.get("feature_names")

    device = resolve_device(args.device)
    if device.type == "cuda":
        configure_cuda_runtime(device)
        gpu_name = torch.cuda.get_device_name(device)
        print(f"Using CUDA device: {device} ({gpu_name})")
    else:
        print("Using CPU device")
    print(
        f"CPU runtime: torch_threads={cpu_threads} "
        f"dataloader_workers={data_workers} "
        f"(reserve_cores={args.cpu_reserve_cores})"
    )

    test_split = load_dense_split(
        csv_path=test_csv,
        metadata_json_path=test_metadata_json,
        target_column=target_column,
        sample_weight_column=sample_weight_column,
    )
    if (
        isinstance(feature_names_from_checkpoint, list)
        and list(map(str, feature_names_from_checkpoint)) != test_split.feature_names
    ):
        raise ValueError(
            "Checkpoint feature_names do not match encoded_feature_names in test metadata."
        )

    features, labels, dataset_cached_on_device = maybe_cache_eval_on_device(
        features=test_split.features,
        labels=test_split.labels,
        device=device,
    )
    loader_result = build_loader(
        features_bf=features,
        labels=labels,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=data_workers,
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

    input_size = int(checkpoint.get("input_size", test_split.features.shape[1]))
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

    evaluator = DirectInputSNNEvaluator(
        model=model,
        device=device,
        num_steps=timesteps,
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
    sample_weight = (
        test_split.sample_weights.cpu().numpy()
        if test_split.sample_weights is not None
        else None
    )
    metrics = evaluate_binary_classifier(
        y_true=y_true.numpy(),
        y_score=y_score.numpy(),
        sample_weight=sample_weight,
        target_fpr=float(args.target_fpr),
        threshold=float(args.decision_threshold),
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
        "pr_auc_unweighted": stats.pr_auc,
        "decision_threshold": args.decision_threshold,
        "target_fpr": args.target_fpr,
        "metrics": metrics,
        "test_csv": str(test_csv),
        "test_metadata_json": str(test_metadata_json),
        "model_path": str(model_path),
        "output_dir": str(output_dir),
        "timesteps": timesteps,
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

    confusion_matrix = metrics["confusion_matrix"]
    _plot_confusion_matrix(
        tn=float(confusion_matrix["tn"]),
        fp=float(confusion_matrix["fp"]),
        fn=float(confusion_matrix["fn"]),
        tp=float(confusion_matrix["tp"]),
        out_path=output_dir / "confusion_matrix.png",
    )
    _plot_score_distribution(y_true, y_score, output_dir / "score_distribution.png")
    _plot_recall_fpr(
        recall=float(metrics["recall"]),
        false_positive_rate=float(metrics["false_positive_rate"]),
        precision=float(metrics["precision"]),
        f1=float(metrics["f1"]),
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
