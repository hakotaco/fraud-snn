from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class TabularPreprocessingArtifacts:
    continuous_columns: list[str]
    boolean_columns: list[str]
    categorical_columns: list[str]
    categorical_levels: dict[str, list[str]]
    continuous_min: dict[str, float]
    continuous_max: dict[str, float]
    encoded_feature_names: list[str]


def load_json_mapping(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def load_json_list(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return [str(item) for item in payload]


def _validate_feature_types(feature_types: dict[str, str]) -> None:
    allowed = {"continuous", "boolean", "categorical"}
    bad = [col for col, kind in feature_types.items() if kind not in allowed]
    if bad:
        raise ValueError(f"Invalid feature types for columns: {bad}")


def _coerce_boolean_to_float(series: pd.Series) -> pd.Series:
    lowered = series.astype(str).str.strip().str.lower()
    mapped = lowered.map(
        {
            "1": 1.0,
            "true": 1.0,
            "t": 1.0,
            "yes": 1.0,
            "y": 1.0,
            "0": 0.0,
            "false": 0.0,
            "f": 0.0,
            "no": 0.0,
            "n": 0.0,
        }
    )
    numeric = pd.to_numeric(series, errors="coerce")
    mapped = mapped.where(~mapped.isna(), (numeric != 0).astype(float))
    return mapped.fillna(0.0).astype(float)


def fit_tabular_preprocessor(
    df: pd.DataFrame,
    feature_types: dict[str, str],
    excluded_columns: set[str] | None = None,
) -> TabularPreprocessingArtifacts:
    _validate_feature_types(feature_types)
    excluded = excluded_columns or set()

    working_feature_types = {
        col: col_type for col, col_type in feature_types.items() if col not in excluded
    }
    missing = [col for col in working_feature_types if col not in df.columns]
    if missing:
        raise ValueError(f"Columns missing in dataframe: {missing}")

    continuous_columns = [
        col for col, col_type in working_feature_types.items() if col_type == "continuous"
    ]
    boolean_columns = [
        col for col, col_type in working_feature_types.items() if col_type == "boolean"
    ]
    categorical_columns = [
        col for col, col_type in working_feature_types.items() if col_type == "categorical"
    ]

    continuous_min: dict[str, float] = {}
    continuous_max: dict[str, float] = {}
    for col in continuous_columns:
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().all():
            continuous_min[col] = 0.0
            continuous_max[col] = 1.0
        else:
            continuous_min[col] = float(vals.min(skipna=True))
            continuous_max[col] = float(vals.max(skipna=True))

    categorical_levels: dict[str, list[str]] = {}
    for col in categorical_columns:
        levels = sorted(
            df[col].astype("string").fillna("").str.strip().replace("<NA>", "").unique()
        )
        categorical_levels[col] = [level for level in levels if level]

    encoded_feature_names = list(continuous_columns) + list(boolean_columns)
    for col in categorical_columns:
        encoded_feature_names.extend([f"{col}__{level}" for level in categorical_levels[col]])

    return TabularPreprocessingArtifacts(
        continuous_columns=continuous_columns,
        boolean_columns=boolean_columns,
        categorical_columns=categorical_columns,
        categorical_levels=categorical_levels,
        continuous_min=continuous_min,
        continuous_max=continuous_max,
        encoded_feature_names=encoded_feature_names,
    )


def transform_tabular(
    df: pd.DataFrame,
    artifacts: TabularPreprocessingArtifacts,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    if artifacts.continuous_columns:
        numeric_df = df[artifacts.continuous_columns].apply(pd.to_numeric, errors="coerce")
        fill_map = {col: artifacts.continuous_min[col] for col in artifacts.continuous_columns}
        numeric_df = numeric_df.fillna(fill_map)

        cont_out: dict[str, pd.Series] = {}
        for col in artifacts.continuous_columns:
            min_v = float(artifacts.continuous_min[col])
            max_v = float(artifacts.continuous_max[col])
            denom = max_v - min_v
            if denom == 0.0:
                cont_out[col] = pd.Series(0.0, index=df.index, dtype=float)
            else:
                cont_out[col] = ((numeric_df[col] - min_v) / denom).clip(0.0, 1.0).astype(float)
        frames.append(pd.DataFrame(cont_out, index=df.index))

    if artifacts.boolean_columns:
        bool_out = {col: _coerce_boolean_to_float(df[col]) for col in artifacts.boolean_columns}
        frames.append(pd.DataFrame(bool_out, index=df.index))

    if artifacts.categorical_columns:
        cat_cols: dict[str, pd.Categorical] = {}
        for col in artifacts.categorical_columns:
            levels = artifacts.categorical_levels.get(col, [])
            if not levels:
                continue
            values = df[col].astype("string").fillna("").str.strip().replace("<NA>", "")
            cat_cols[col] = pd.Categorical(values, categories=levels)

        if cat_cols:
            cat_df = pd.DataFrame(cat_cols, index=df.index)
            cat_onehot = pd.get_dummies(cat_df, prefix_sep="__", dtype=float)
            frames.append(cat_onehot)

    out = pd.concat(frames, axis=1) if frames else pd.DataFrame(index=df.index)
    out = out.reindex(columns=artifacts.encoded_feature_names, fill_value=0.0)
    return out.astype(float).copy()


def build_processed_dataset(
    df: pd.DataFrame,
    artifacts: TabularPreprocessingArtifacts,
    pass_through_columns: list[str] | None = None,
) -> pd.DataFrame:
    features = transform_tabular(df=df, artifacts=artifacts)
    if not pass_through_columns:
        return features

    kept = [column for column in pass_through_columns if column in df.columns]
    if not kept:
        return features
    return pd.concat([features, df[kept].copy()], axis=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Normalize continuous features to [0,1] and one-hot encode categorical "
            "features using a user-provided feature-type mapping."
        )
    )
    parser.add_argument("--input-csv", required=True, help="Input CSV to convert.")
    parser.add_argument(
        "--output-csv",
        required=True,
        help="Output CSV path for normalized/one-hot encoded dataset.",
    )
    parser.add_argument(
        "--artifacts-json",
        required=True,
        help="Where to write fitted preprocessing artifacts.",
    )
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
    parser.add_argument(
        "--pass-through-columns-json",
        default="",
        help="Optional path to a JSON list of columns to append after encoding.",
    )
    return parser.parse_args()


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
    pass_through_columns = (
        load_json_list(Path(args.pass_through_columns_json))
        if args.pass_through_columns_json
        else []
    )

    df = pd.read_csv(input_csv)
    artifacts = fit_tabular_preprocessor(
        df=df,
        feature_types=feature_types,
        excluded_columns=excluded_columns,
    )
    processed = build_processed_dataset(
        df=df,
        artifacts=artifacts,
        pass_through_columns=pass_through_columns,
    )

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output_csv, index=False)

    artifacts_json = Path(args.artifacts_json)
    artifacts_json.parent.mkdir(parents=True, exist_ok=True)
    artifacts_json.write_text(json.dumps(asdict(artifacts), indent=2), encoding="utf-8")

    print("=== Tabular Preprocessing ===")
    print(f"Input CSV: {input_csv}")
    print(f"Output CSV: {output_csv}")
    print(f"Artifacts JSON: {artifacts_json}")
    print(
        "Feature groups: "
        f"continuous={len(artifacts.continuous_columns)}, "
        f"boolean={len(artifacts.boolean_columns)}, "
        f"categorical={len(artifacts.categorical_columns)}"
    )
    print(f"Encoded feature count: {len(artifacts.encoded_feature_names)}")


if __name__ == "__main__":
    main()
