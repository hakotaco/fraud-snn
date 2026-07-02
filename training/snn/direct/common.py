from __future__ import annotations

import csv
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch
from torch.utils.data import DataLoader, TensorDataset

from training.snn.net import BinaryClassificationStats, FraudSNNMLP, SNNTrainer, WeightedCECountLoss, _average_precision_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_cpu_runtime(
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

    workers = num_workers if num_workers > 0 else 0
    return threads, workers


def load_feature_names(metadata_json_path: Path) -> list[str]:
    payload = json.loads(metadata_json_path.read_text(encoding="utf-8"))
    feature_names = payload.get("encoded_feature_names")
    if not isinstance(feature_names, list) or not feature_names:
        raise ValueError(
            f"encoded_feature_names missing or empty in metadata file: {metadata_json_path}"
        )
    cleaned = [str(name) for name in feature_names]
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"Duplicate encoded_feature_names in {metadata_json_path}")
    return cleaned


@dataclass(frozen=True)
class DenseSplit:
    features: torch.Tensor
    labels: torch.Tensor
    sample_weights: torch.Tensor | None
    split_name: str
    feature_names: list[str]


def load_dense_split(
    csv_path: Path,
    metadata_json_path: Path,
    target_column: str,
    sample_weight_column: str,
) -> DenseSplit:
    feature_names = load_feature_names(metadata_json_path)
    expected_columns = set(feature_names + [target_column])
    sample_weight_column = sample_weight_column.strip()
    if sample_weight_column:
        expected_columns.add(sample_weight_column)

    rows_x: list[list[float]] = []
    rows_y: list[int] = []
    rows_w: list[float] = []

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        missing = [name for name in expected_columns if name not in header]
        if missing:
            raise ValueError(
                f"CSV is missing required columns in {csv_path}: {sorted(missing)}"
            )

        for row in reader:
            rows_x.append([float(row[name]) for name in feature_names])
            rows_y.append(int(float(row[target_column])))
            if sample_weight_column:
                rows_w.append(float(row[sample_weight_column]))

    if not rows_x:
        raise ValueError(f"No rows found in {csv_path}")

    features = torch.tensor(rows_x, dtype=torch.float32)
    labels = torch.tensor(rows_y, dtype=torch.long)
    sample_weights = (
        torch.tensor(rows_w, dtype=torch.float32) if sample_weight_column else None
    )

    if features.ndim != 2:
        raise ValueError(
            f"Expected dense features [B, F], got shape {tuple(features.shape)}"
        )
    if labels.ndim != 1:
        labels = labels.view(-1)
    if sample_weights is not None and sample_weights.ndim != 1:
        sample_weights = sample_weights.view(-1)
    if features.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Sample mismatch: features rows={features.shape[0]}, labels={labels.shape[0]}"
        )
    if sample_weights is not None and sample_weights.shape[0] != labels.shape[0]:
        raise ValueError(
            "Sample mismatch between sample weights and labels: "
            f"{sample_weights.shape[0]} vs {labels.shape[0]}"
        )

    return DenseSplit(
        features=features,
        labels=labels,
        sample_weights=sample_weights,
        split_name=csv_path.stem,
        feature_names=feature_names,
    )


class LoaderBuildResult(NamedTuple):
    loader: DataLoader
    dataset_on_device: bool


def tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def format_gib(num_bytes: int) -> str:
    gib = 1024**3
    return f"{num_bytes / gib:.2f} GiB"


def configure_cuda_runtime(device: torch.device) -> None:
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def maybe_cache_train_valid_on_device(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    valid_features: torch.Tensor,
    valid_labels: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    if device.type != "cuda":
        return train_features, train_labels, valid_features, valid_labels, False

    free_mem, _ = torch.cuda.mem_get_info(device)
    dataset_bytes = sum(
        tensor_nbytes(tensor)
        for tensor in (train_features, train_labels, valid_features, valid_labels)
    )
    cache_budget = int(free_mem * 0.7)
    if dataset_bytes > cache_budget:
        print(
            "Dataset cache: staying on CPU "
            f"(dataset={format_gib(dataset_bytes)}, free_vram={format_gib(free_mem)})"
        )
        return train_features, train_labels, valid_features, valid_labels, False

    print(
        "Dataset cache: moving train/valid tensors to GPU "
        f"(dataset={format_gib(dataset_bytes)}, free_vram={format_gib(free_mem)})"
    )
    return (
        train_features.to(device, non_blocking=True),
        train_labels.to(device, non_blocking=True),
        valid_features.to(device, non_blocking=True),
        valid_labels.to(device, non_blocking=True),
        True,
    )


def maybe_cache_eval_on_device(
    features: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    if device.type != "cuda":
        return features, labels, False

    free_mem, _ = torch.cuda.mem_get_info(device)
    dataset_bytes = tensor_nbytes(features) + tensor_nbytes(labels)
    cache_budget = int(free_mem * 0.7)
    if dataset_bytes > cache_budget:
        print(
            "Dataset cache: staying on CPU "
            f"(dataset={format_gib(dataset_bytes)}, free_vram={format_gib(free_mem)})"
        )
        return features, labels, False

    print(
        "Dataset cache: moving eval tensors to GPU "
        f"(dataset={format_gib(dataset_bytes)}, free_vram={format_gib(free_mem)})"
    )
    return (
        features.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
        True,
    )


def label_distribution(labels: torch.Tensor) -> tuple[int, int, float]:
    labels = labels.view(-1)
    total = int(labels.numel())
    pos = int((labels == 1).sum().item())
    neg = total - pos
    pos_rate = (pos / total) if total > 0 else 0.0
    return neg, pos, pos_rate


def build_loader(
    features_bf: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
) -> LoaderBuildResult:
    ds = TensorDataset(features_bf.to(torch.float32), labels)
    dataset_on_device = features_bf.device.type == "cuda"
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
        loader=DataLoader(ds, **loader_kwargs),
        dataset_on_device=dataset_on_device,
    )


def resolve_device(device_arg: str) -> torch.device:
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


def expand_dense_batch(batch_x: torch.Tensor, num_steps: int, device: torch.device) -> torch.Tensor:
    if batch_x.ndim != 2:
        raise ValueError(
            f"Expected dense batch shape [B, F], got {tuple(batch_x.shape)}"
        )
    non_blocking = device.type == "cuda"
    x_bf = batch_x.to(device, non_blocking=non_blocking)
    return x_bf.unsqueeze(0).expand(int(num_steps), -1, -1)


class DirectInputSNNTrainer(SNNTrainer):
    def __init__(
        self,
        *,
        num_steps: int,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.num_steps = int(num_steps)

    def _forward_batch(
        self,
        batch_x: torch.Tensor,
        batch_y: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        non_blocking = self.device.type == "cuda"
        x_tbf = expand_dense_batch(batch_x, self.num_steps, self.device)
        y = batch_y.to(self.device, non_blocking=non_blocking).long()

        spk_out, _ = self.model(x_tbf)
        loss = self.loss_fn(spk_out, y)

        logits = spk_out.sum(dim=0)
        preds = logits.argmax(dim=1)
        probs = torch.softmax(logits, dim=1)[:, 1]
        return loss, preds, y, probs

    @torch.no_grad()
    def evaluate_detailed(
        self, loader: torch.utils.data.DataLoader
    ) -> BinaryClassificationStats:
        return _evaluate_direct_epoch(
            model=self.model,
            loader=loader,
            device=self.device,
            loss_fn=self.loss_fn,
            num_steps=self.num_steps,
            collect_outputs=False,
        )[0]


class DirectInputSNNEvaluator:
    def __init__(
        self,
        model: FraudSNNMLP,
        device: torch.device,
        num_steps: int,
        class_weights: torch.Tensor | None = None,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.num_steps = int(num_steps)
        self.loss_fn = WeightedCECountLoss(
            class_weights.to(device) if class_weights is not None else None
        )

    @torch.no_grad()
    def evaluate(
        self,
        loader: torch.utils.data.DataLoader,
        return_outputs: bool = False,
    ) -> tuple[BinaryClassificationStats, dict[str, torch.Tensor] | None]:
        return _evaluate_direct_epoch(
            model=self.model,
            loader=loader,
            device=self.device,
            loss_fn=self.loss_fn,
            num_steps=self.num_steps,
            collect_outputs=return_outputs,
        )


@torch.no_grad()
def _evaluate_direct_epoch(
    *,
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    loss_fn: WeightedCECountLoss,
    num_steps: int,
    collect_outputs: bool,
) -> tuple[BinaryClassificationStats, dict[str, torch.Tensor] | None]:
    model.eval()
    non_blocking = device.type == "cuda"

    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    total_correct = torch.zeros((), device=device, dtype=torch.long)
    total_samples = torch.zeros((), device=device, dtype=torch.long)
    tp = torch.zeros((), device=device, dtype=torch.long)
    tn = torch.zeros((), device=device, dtype=torch.long)
    fp = torch.zeros((), device=device, dtype=torch.long)
    fn = torch.zeros((), device=device, dtype=torch.long)
    y_true_all: list[torch.Tensor] = []
    y_pred_all: list[torch.Tensor] = []
    y_score_all: list[torch.Tensor] = []

    for batch_x, batch_y in loader:
        x_tbf = expand_dense_batch(batch_x, num_steps, device)
        y = batch_y.to(device, non_blocking=non_blocking).long()

        spk_out, _ = model(x_tbf)
        loss = loss_fn(spk_out, y)

        logits = spk_out.sum(dim=0)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = logits.argmax(dim=1)
        tp += ((preds == 1) & (y == 1)).sum()
        tn += ((preds == 0) & (y == 0)).sum()
        fp += ((preds == 1) & (y == 0)).sum()
        fn += ((preds == 0) & (y == 1)).sum()

        bs = y.size(0)
        total_loss += loss.detach() * bs
        total_correct += (preds == y).sum()
        total_samples += torch.tensor(bs, device=device, dtype=torch.long)

        y_true_all.append(y.detach())
        y_score_all.append(probs.detach())
        if collect_outputs:
            y_pred_all.append(preds.detach())

    total_samples_i = int(total_samples.item())
    if total_samples_i == 0:
        empty = BinaryClassificationStats(
            loss=0.0,
            accuracy=0.0,
            pr_auc=0.0,
            tn=0,
            fp=0,
            fn=0,
            tp=0,
            precision=0.0,
            recall=0.0,
            false_positive_rate=0.0,
        )
        return empty, None

    if collect_outputs:
        y_true = torch.cat(y_true_all).to("cpu")
        y_pred = torch.cat(y_pred_all).to("cpu")
        y_score = torch.cat(y_score_all).to("cpu")
    else:
        y_true = (
            torch.cat(y_true_all).to("cpu")
            if y_true_all
            else torch.empty(0, dtype=torch.long)
        )
        y_pred = torch.empty(0, dtype=torch.long)
        y_score = (
            torch.cat(y_score_all).to("cpu")
            if y_score_all
            else torch.empty(0, dtype=torch.float32)
        )

    tp_i = int(tp.item())
    tn_i = int(tn.item())
    fp_i = int(fp.item())
    fn_i = int(fn.item())
    stats = BinaryClassificationStats(
        loss=float((total_loss / total_samples_i).item()),
        accuracy=float((total_correct.to(torch.float32) / total_samples_i).item()),
        pr_auc=_average_precision_score(y_true=y_true, y_score=y_score),
        tn=tn_i,
        fp=fp_i,
        fn=fn_i,
        tp=tp_i,
        precision=tp_i / (tp_i + fp_i) if (tp_i + fp_i) > 0 else 0.0,
        recall=tp_i / (tp_i + fn_i) if (tp_i + fn_i) > 0 else 0.0,
        false_positive_rate=fp_i / (fp_i + tn_i) if (fp_i + tn_i) > 0 else 0.0,
    )

    if not collect_outputs:
        return stats, None

    return stats, {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_score": y_score,
    }
