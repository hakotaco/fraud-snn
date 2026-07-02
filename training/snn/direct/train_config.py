from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DEFAULT_CONFIG_PATH = Path("public_snn/training/snn/direct/train_config.json")


@dataclass
class DirectSNNTrainingConfig:
    train_csv: str = "data/tabular_encoded/train.csv"
    validation_csv: str = "data/tabular_encoded/valid.csv"
    train_metadata_json: str = "data/tabular_encoded/train.json"
    validation_metadata_json: str = "data/tabular_encoded/valid.json"
    output_dir: str = "artifacts/snn/direct_tabular"

    timesteps: int = 20
    target_column: str = "label"
    sample_weight_column: str = ""

    epochs: int = 100
    batch_size: int = 1024
    learning_rate: float = 8e-4
    weight_decay: float = 5e-4

    hidden_size_1: int = 128
    hidden_size_2: int = 64
    beta: float = 0.95

    num_workers: int = 6
    cpu_num_threads: int = 0
    cpu_reserve_cores: int = 2
    seed: int = 42
    early_stopping_enabled: bool = True
    early_stopping_metric: str = "pr_auc"
    early_stopping_patience: int = 8
    early_stopping_min_delta: float = 0.0005

    class_weights: list[float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.class_weights is None:
            self.class_weights = [1.0, 14.0]
        self.early_stopping_metric = self.early_stopping_metric.strip().lower()
        if self.timesteps <= 0:
            raise ValueError("timesteps must be > 0")
        if self.early_stopping_metric != "pr_auc":
            raise ValueError(
                "early_stopping_metric must be 'pr_auc' for SNN training"
            )
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must be >= 0")
        if self.early_stopping_min_delta < 0:
            raise ValueError("early_stopping_min_delta must be >= 0")


def _validate_config_payload(payload: dict[str, Any]) -> None:
    required = set(DirectSNNTrainingConfig.__annotations__.keys())
    unknown = sorted(set(payload.keys()) - required)
    if unknown:
        raise ValueError(f"Unknown keys in config: {unknown}")


def load_config(config_path: Path | None = None) -> DirectSNNTrainingConfig:
    path = config_path or DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Direct-input SNN training config not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Config file must contain a JSON object")

    _validate_config_payload(payload)
    return DirectSNNTrainingConfig(**payload)


def save_default_config(path: Path | None = None) -> Path:
    out = path or DEFAULT_CONFIG_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    default_payload = asdict(DirectSNNTrainingConfig())
    out.write_text(json.dumps(default_payload, indent=2), encoding="utf-8")
    return out
