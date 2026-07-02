from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import snntorch as snn
from snntorch import surrogate
import torch
import torch.nn.functional as F
import torch.nn as nn


class FraudSNNMLP(nn.Module):
    """Simple feed-forward SNN for binary classification over spike trains.

    Input shape: [T, B, F]
    Output spk/mem shape: [T, B, C]
    """

    def __init__(
        self,
        input_size: int,
        hidden_size_1: int = 256,
        hidden_size_2: int = 128,
        num_classes: int = 2,
        beta: float = 0.95,
    ) -> None:
        super().__init__()

        spike_grad = surrogate.fast_sigmoid(slope=25)

        self.fc1 = nn.Linear(input_size, hidden_size_1)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.fc2 = nn.Linear(hidden_size_1, hidden_size_2)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.fc_out = nn.Linear(hidden_size_2, num_classes)
        self.lif_out = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape [T, B, F], got {tuple(x.shape)}")

        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem_out = self.lif_out.init_leaky()

        spk_out_rec: list[torch.Tensor] = []
        mem_out_rec: list[torch.Tensor] = []

        for step in range(x.size(0)):
            cur1 = self.fc1(x[step])
            spk1, mem1 = self.lif1(cur1, mem1)

            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            cur_out = self.fc_out(spk2)
            spk_out, mem_out = self.lif_out(cur_out, mem_out)

            spk_out_rec.append(spk_out)
            mem_out_rec.append(mem_out)

        return torch.stack(spk_out_rec, dim=0), torch.stack(mem_out_rec, dim=0)


@dataclass
class EpochStats:
    loss: float
    accuracy: float


@dataclass
class BinaryClassificationStats(EpochStats):
    pr_auc: float
    tn: int
    fp: int
    fn: int
    tp: int
    precision: float
    recall: float
    false_positive_rate: float


class WeightedCECountLoss(nn.Module):
    """Weighted CE on timestep-summed output spikes (ce_count-style objective)."""

    def __init__(self, class_weights: torch.Tensor | None = None) -> None:
        super().__init__()
        if class_weights is not None and class_weights.numel() > 0:
            self.register_buffer("class_weights", class_weights.to(torch.float32))
        else:
            self.class_weights = None

    def forward(self, spk_out: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        spike_counts = spk_out.sum(dim=0)
        if self.class_weights is None:
            return F.cross_entropy(spike_counts, targets)
        return F.cross_entropy(spike_counts, targets, weight=self.class_weights)


def _average_precision_score(y_true: torch.Tensor, y_score: torch.Tensor) -> float:
    if y_true.numel() == 0:
        return 0.0
    y_true = y_true.to(torch.float32)
    y_score = y_score.to(torch.float32)
    positives = float(y_true.sum().item())
    if positives <= 0.0:
        return 0.0

    order = torch.argsort(y_score, descending=True)
    y_sorted = y_true[order]

    tp = torch.cumsum(y_sorted, dim=0)
    fp = torch.cumsum(1.0 - y_sorted, dim=0)

    precision = tp / torch.clamp(tp + fp, min=1e-12)
    recall = tp / positives

    recall_shifted = torch.cat(
        [torch.tensor([0.0], dtype=recall.dtype, device=recall.device), recall[:-1]], dim=0
    )
    ap = torch.sum((recall - recall_shifted) * precision)
    return float(ap.item())


@torch.no_grad()
def _evaluate_epoch_core(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    loss_fn: Any,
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
        x_tbf = batch_x.permute(1, 0, 2).to(device, non_blocking=non_blocking)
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
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp_i / (tp_i + fn_i) if (tp_i + fn_i) > 0 else 0.0
    false_positive_rate = fp_i / (fp_i + tn_i) if (fp_i + tn_i) > 0 else 0.0
    pr_auc = _average_precision_score(y_true=y_true, y_score=y_score)

    stats = BinaryClassificationStats(
        loss=float((total_loss / total_samples_i).item()),
        accuracy=float((total_correct.to(torch.float32) / total_samples_i).item()),
        pr_auc=pr_auc,
        tn=tn_i,
        fp=fp_i,
        fn=fn_i,
        tp=tp_i,
        precision=tp_i / (tp_i + fp_i) if (tp_i + fp_i) > 0 else 0.0,
        recall=recall,
        false_positive_rate=false_positive_rate,
    )

    if not collect_outputs:
        return stats, None

    return stats, {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_score": y_score,
    }


class SNNTrainer:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        class_weights: torch.Tensor | None = None,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.loss_fn = WeightedCECountLoss(
            class_weights.to(device) if class_weights is not None else None
        )

    def _forward_batch(
        self,
        batch_x: torch.Tensor,
        batch_y: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # DataLoader gives [B, T, F]; model expects [T, B, F].
        non_blocking = self.device.type == "cuda"
        x_tbf = batch_x.permute(1, 0, 2).to(
            self.device, non_blocking=non_blocking
        )
        y = batch_y.to(self.device, non_blocking=non_blocking).long()

        spk_out, _ = self.model(x_tbf)
        loss = self.loss_fn(spk_out, y)

        logits = spk_out.sum(dim=0)
        preds = logits.argmax(dim=1)
        probs = torch.softmax(logits, dim=1)[:, 1]
        return loss, preds, y, probs

    def train_epoch(self, loader: torch.utils.data.DataLoader) -> EpochStats:
        stats = self.train_epoch_with_metrics(loader)
        return EpochStats(loss=stats.loss, accuracy=stats.accuracy)

    def train_epoch_with_metrics(
        self,
        loader: torch.utils.data.DataLoader,
    ) -> BinaryClassificationStats:
        self.model.train()
        total_loss = torch.zeros((), device=self.device, dtype=torch.float32)
        total_correct = torch.zeros((), device=self.device, dtype=torch.long)
        total_samples = torch.zeros((), device=self.device, dtype=torch.long)
        tp = torch.zeros((), device=self.device, dtype=torch.long)
        tn = torch.zeros((), device=self.device, dtype=torch.long)
        fp = torch.zeros((), device=self.device, dtype=torch.long)
        fn = torch.zeros((), device=self.device, dtype=torch.long)
        y_true_epoch: list[torch.Tensor] = []
        y_score_epoch: list[torch.Tensor] = []

        for batch_x, batch_y in loader:
            self.optimizer.zero_grad(set_to_none=True)
            loss, preds, y, probs = self._forward_batch(batch_x, batch_y)
            loss.backward()
            self.optimizer.step()

            bs = y.size(0)
            total_loss += loss.detach() * bs
            total_correct += (preds == y).sum()
            total_samples += torch.tensor(bs, device=self.device, dtype=torch.long)
            tp += ((preds == 1) & (y == 1)).sum()
            tn += ((preds == 0) & (y == 0)).sum()
            fp += ((preds == 1) & (y == 0)).sum()
            fn += ((preds == 0) & (y == 1)).sum()
            y_true_epoch.append(y.detach())
            y_score_epoch.append(probs.detach())

        total_samples_i = int(total_samples.item())
        if total_samples_i == 0:
            return BinaryClassificationStats(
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

        tp_i = int(tp.item())
        tn_i = int(tn.item())
        fp_i = int(fp.item())
        fn_i = int(fn.item())
        y_true_cpu = torch.cat(y_true_epoch).to("cpu")
        y_score_cpu = torch.cat(y_score_epoch).to("cpu")

        return BinaryClassificationStats(
            loss=float((total_loss / total_samples_i).item()),
            accuracy=float((total_correct.to(torch.float32) / total_samples_i).item()),
            pr_auc=_average_precision_score(
                y_true=y_true_cpu,
                y_score=y_score_cpu,
            ),
            tn=tn_i,
            fp=fp_i,
            fn=fn_i,
            tp=tp_i,
            precision=tp_i / (tp_i + fp_i) if (tp_i + fp_i) > 0 else 0.0,
            recall=tp_i / (tp_i + fn_i) if (tp_i + fn_i) > 0 else 0.0,
            false_positive_rate=fp_i / (fp_i + tn_i) if (fp_i + tn_i) > 0 else 0.0,
        )

    @torch.no_grad()
    def evaluate(self, loader: torch.utils.data.DataLoader) -> EpochStats:
        stats = self.evaluate_detailed(loader)
        return EpochStats(loss=stats.loss, accuracy=stats.accuracy)

    @torch.no_grad()
    def evaluate_detailed(
        self, loader: torch.utils.data.DataLoader
    ) -> BinaryClassificationStats:
        stats, _ = _evaluate_epoch_core(
            model=self.model,
            loader=loader,
            device=self.device,
            loss_fn=self.loss_fn,
            collect_outputs=False,
        )
        return stats


class SNNEvaluator:
    """Standalone evaluator that shares the exact same eval path as training/validation."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        class_weights: torch.Tensor | None = None,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.loss_fn = WeightedCECountLoss(
            class_weights.to(device) if class_weights is not None else None
        )

    @torch.no_grad()
    def evaluate(
        self,
        loader: torch.utils.data.DataLoader,
        return_outputs: bool = False,
    ) -> tuple[BinaryClassificationStats, dict[str, torch.Tensor] | None]:
        return _evaluate_epoch_core(
            model=self.model,
            loader=loader,
            device=self.device,
            loss_fn=self.loss_fn,
            collect_outputs=return_outputs,
        )
