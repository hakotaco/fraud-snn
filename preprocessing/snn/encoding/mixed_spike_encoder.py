from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from snntorch import spikegen

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.append(str(THIS_DIR))

from tabular_preprocessor import (  # noqa: E402
    TabularPreprocessingArtifacts,
    fit_tabular_preprocessor,
    load_json_list,
    load_json_mapping,
    transform_tabular,
)


@dataclass
class SpikeEncodingResult:
    spikes: torch.Tensor
    encoded_feature_names: list[str]
    artifacts: TabularPreprocessingArtifacts


@dataclass
class NegativeSamplingSummary:
    enabled: bool
    negative_fraction: float
    random_seed: int


def transform_to_spike_trains(
    df: pd.DataFrame,
    artifacts: TabularPreprocessingArtifacts,
    num_steps: int = 20,
    continuous_encoding: str = "latency",
) -> SpikeEncodingResult:
    if num_steps <= 0:
        raise ValueError("num_steps must be > 0")

    features_df = transform_tabular(df=df, artifacts=artifacts)
    encoded_feature_names = artifacts.encoded_feature_names

    cont_cols = list(artifacts.continuous_columns)
    non_cont_cols = [col for col in encoded_feature_names if col not in set(cont_cols)]

    blocks: list[torch.Tensor] = []

    if cont_cols:
        cont_matrix = torch.tensor(features_df[cont_cols].to_numpy(), dtype=torch.float32)
        if continuous_encoding == "latency":
            cont_spikes = spikegen.latency(
                cont_matrix,
                num_steps=num_steps,
                normalize=True,
                linear=True,
                clip=True,
            )
        elif continuous_encoding == "rate":
            cont_spikes = spikegen.rate(cont_matrix, num_steps=num_steps)
        else:
            raise ValueError("continuous_encoding must be 'latency' or 'rate'")
        blocks.append(cont_spikes.to(torch.float32))

    if non_cont_cols:
        non_cont_matrix = torch.tensor(
            features_df[non_cont_cols].to_numpy(),
            dtype=torch.float32,
        )
        non_cont_spikes = spikegen.rate(non_cont_matrix, num_steps=num_steps)
        blocks.append(non_cont_spikes.to(torch.float32))

    if not blocks:
        raise ValueError("No input features available for spike encoding")

    spikes = torch.cat(blocks, dim=2)
    return SpikeEncodingResult(
        spikes=spikes,
        encoded_feature_names=encoded_feature_names,
        artifacts=artifacts,
    )


def _extract_class_labels(
    df: pd.DataFrame,
    target_column: str,
) -> torch.Tensor:
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' is missing from input CSV. "
            "Cannot generate labels for SNN training."
        )

    raw = pd.to_numeric(df[target_column], errors="coerce")
    if raw.isna().any():
        bad_count = int(raw.isna().sum())
        raise ValueError(
            f"Found {bad_count} non-numeric labels in target column '{target_column}'."
        )

    labels = raw.astype(int)
    unique_vals = set(labels.unique().tolist())
    if not unique_vals.issubset({0, 1}):
        raise ValueError(
            f"Target column '{target_column}' must be binary 0/1, got values: {sorted(unique_vals)}"
        )
    return torch.tensor(labels.to_numpy(), dtype=torch.long)


def _build_label_spike_trains(
    labels: torch.Tensor,
    num_steps: int,
    num_classes: int = 2,
) -> torch.Tensor:
    onehot = F.one_hot(labels, num_classes=num_classes).to(torch.float32)
    return spikegen.rate(onehot, num_steps=num_steps).to(torch.float32)


def _trim_negative_rows(
    df: pd.DataFrame,
    target_column: str,
    negative_fraction: float,
    random_seed: int,
) -> tuple[pd.DataFrame, NegativeSamplingSummary]:
    if not 0.0 <= negative_fraction <= 1.0:
        raise ValueError("negative_fraction must be in the range [0.0, 1.0]")
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' is missing from input CSV. "
            "Cannot trim SNN dataset by label."
        )

    labels = pd.to_numeric(df[target_column], errors="coerce")
    if labels.isna().any():
        bad_count = int(labels.isna().sum())
        raise ValueError(
            f"Found {bad_count} non-numeric labels in target column '{target_column}'."
        )

    labels = labels.astype(int)
    unique_vals = set(labels.unique().tolist())
    if not unique_vals.issubset({0, 1}):
        raise ValueError(
            f"Target column '{target_column}' must be binary 0/1, got values: {sorted(unique_vals)}"
        )

    if negative_fraction >= 1.0 or int((labels == 0).sum()) == 0:
        return df.reset_index(drop=True), NegativeSamplingSummary(
            enabled=negative_fraction < 1.0,
            negative_fraction=negative_fraction,
            random_seed=random_seed,
        )

    positive_df = df.loc[labels == 1]
    negative_df = df.loc[labels == 0]
    retained_negative_rows = int(round(int((labels == 0).sum()) * negative_fraction))
    retained_negative_rows = max(0, min(retained_negative_rows, len(negative_df)))

    if retained_negative_rows > 0:
        sampled_negative_df = negative_df.sample(
            n=retained_negative_rows,
            random_state=random_seed,
            replace=False,
        )
        retained_df = (
            pd.concat([positive_df, sampled_negative_df], axis=0)
            .sort_index()
            .reset_index(drop=True)
        )
    else:
        retained_df = positive_df.sort_index().reset_index(drop=True)

    return retained_df, NegativeSamplingSummary(
        enabled=True,
        negative_fraction=negative_fraction,
        random_seed=random_seed,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create mixed-type spike trains from a CSV using a user-provided schema."
    )
    parser.add_argument("--input-csv", required=True, help="CSV used for encoding.")
    parser.add_argument(
        "--feature-types-json",
        required=True,
        help="Path to a JSON object mapping column name to continuous/boolean/categorical.",
    )
    parser.add_argument(
        "--excluded-columns-json",
        default="",
        help="Optional path to a JSON list of columns to exclude from encoding.",
    )
    parser.add_argument("--target-column", required=True, help="Binary target column name.")
    parser.add_argument("--num-steps", type=int, default=20, help="Number of SNN time steps.")
    parser.add_argument(
        "--continuous-encoding",
        choices=["latency", "rate"],
        default="rate",
        help="Encoding for continuous features.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to store generated spike tensors and metadata.",
    )
    parser.add_argument(
        "--output-prefix",
        required=True,
        help="Filename prefix for saved outputs.",
    )
    parser.add_argument(
        "--negative-label-fraction",
        type=float,
        default=1.0,
        help=(
            "Fraction of negative-label rows to retain before spike encoding. "
            "All positive-label rows are always kept. Use 1.0 to disable trimming."
        ),
    )
    parser.add_argument(
        "--negative-sampling-seed",
        type=int,
        default=42,
        help="Random seed used when subsampling negative-label rows.",
    )
    return parser.parse_args()


def save_spike_encoding_result(
    result: SpikeEncodingResult,
    labels: torch.Tensor,
    label_spikes: torch.Tensor,
    output_dir: Path,
    output_prefix: str,
    encoding_type: str,
    sampling_summary: NegativeSamplingSummary,
) -> tuple[Path, Path, Path, Path]:
    target_dir = output_dir / encoding_type / output_prefix
    target_dir.mkdir(parents=True, exist_ok=True)
    spikes_path = target_dir / f"{output_prefix}-spikes.pt"
    labels_path = target_dir / f"{output_prefix}-labels.pt"
    label_spikes_path = target_dir / f"{output_prefix}-labels-spikes.pt"
    metadata_path = target_dir / f"{output_prefix}-metadata.json"

    torch.save(result.spikes, spikes_path)
    torch.save(labels, labels_path)
    torch.save(label_spikes, label_spikes_path)
    metadata = {
        "time_steps": int(result.spikes.shape[0]),
        "feature_count": int(result.spikes.shape[2]),
        "label_class_count": int(label_spikes.shape[2]),
        "continuous_feature_count": len(result.artifacts.continuous_columns),
        "boolean_feature_count": len(result.artifacts.boolean_columns),
        "categorical_feature_count": len(result.artifacts.categorical_columns),
        "negative_sampling": {
            "enabled": sampling_summary.enabled,
            "negative_fraction": sampling_summary.negative_fraction,
            "random_seed": sampling_summary.random_seed,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return spikes_path, labels_path, label_spikes_path, metadata_path


def main() -> None:
    args = parse_args()
    input_csv = Path(args.input_csv)
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    feature_types = {
        str(key): str(value)
        for key, value in load_json_mapping(Path(args.feature_types_json)).items()
    }
    excluded_columns = (
        set(load_json_list(Path(args.excluded_columns_json)))
        if args.excluded_columns_json
        else set()
    )

    df = pd.read_csv(input_csv)
    df, sampling_summary = _trim_negative_rows(
        df=df,
        target_column=args.target_column,
        negative_fraction=args.negative_label_fraction,
        random_seed=args.negative_sampling_seed,
    )
    artifacts = fit_tabular_preprocessor(
        df=df,
        feature_types=feature_types,
        excluded_columns=excluded_columns,
    )
    result = transform_to_spike_trains(
        df=df,
        artifacts=artifacts,
        num_steps=args.num_steps,
        continuous_encoding=args.continuous_encoding,
    )
    labels = _extract_class_labels(df=df, target_column=args.target_column)
    label_spikes = _build_label_spike_trains(labels=labels, num_steps=args.num_steps)
    spikes_path, labels_path, label_spikes_path, metadata_path = save_spike_encoding_result(
        result=result,
        labels=labels,
        label_spikes=label_spikes,
        output_dir=Path(args.output_dir),
        output_prefix=args.output_prefix,
        encoding_type=args.continuous_encoding,
        sampling_summary=sampling_summary,
    )

    print("=== Mixed Spike Encoding ===")
    print(f"Input CSV: {args.input_csv}")
    print(f"Encoding: {args.continuous_encoding}")
    print(
        "Output tensor summary: "
        f"time_steps={result.spikes.shape[0]} feature_count={result.spikes.shape[2]}"
    )
    print(
        "Feature groups: "
        f"continuous={len(result.artifacts.continuous_columns)}, "
        f"boolean={len(result.artifacts.boolean_columns)}, "
        f"categorical={len(result.artifacts.categorical_columns)}"
    )
    print(f"Encoded feature count: {len(result.encoded_feature_names)}")
    print(f"Saved spikes tensor to: {spikes_path}")
    print(f"Saved labels tensor to: {labels_path}")
    print(f"Saved label spikes tensor to: {label_spikes_path}")
    print(f"Saved metadata to: {metadata_path}")


if __name__ == "__main__":
    main()
