# fraud-snn

`fraud-snn` is a research-oriented codebase for spiking neural network (SNN) approaches to fraud detection on tabular data. The repository focuses on how structured transaction features can be transformed into spike-based representations and used to train and evaluate lightweight SNN classifiers.

This project accompanies academic work on fraud detection and is intended to make the core experimental pipeline understandable and reusable. In particular, the repository includes code for tabular preprocessing, mixed spike encoding, SNN training, direct-input SNN baselines, evaluation, and runtime profiling.

## Research Focus

The central question in this repository is how SNNs can be applied to fraud detection settings that are naturally tabular rather than event-stream based. The code supports two complementary modeling paths:

- `mixed spike encoding`: continuous features are converted to latency or rate-based spike trains, while boolean and categorical features are represented with rate coding
- `direct-input SNN`: dense tabular features are repeated across timesteps to provide a non-encoded comparison path

Together, these pipelines make it possible to study representation choices, training behavior, inference throughput, and hardware-aware profiling for fraud classification.

## Repository Structure

- `preprocessing/snn/encoding/`: schema-driven tabular preprocessing and spike encoding
- `training/snn/`: spike-train SNN model, training loop, and evaluation scripts
- `training/snn/direct/`: direct-input SNN training and evaluation
- `profiling/`: CPU/GPU runtime and power tracking utilities

## Public Release Note

This public repository was extracted from a larger private research and engineering codebase. The release keeps the core SNN methodology intact while removing company-sensitive dataset details such as internal feature names, raw values, and dataset sizing information. As a result, dataset schema information is expected to be supplied by the user at runtime through configuration files or command-line arguments.

## What The Code Expects

The code assumes access to user-supplied tabular datasets and schema metadata.

- preprocessing expects a feature-type mapping that identifies each feature as `continuous`, `boolean`, or `categorical`
- spike-encoding expects a binary target column name provided at runtime
- spike-train training expects pre-generated tensor splits for train, validation, and test
- direct-input training expects encoded CSV splits together with metadata describing encoded feature order
- profiling utilities optionally use `psutil`, Linux RAPL counters, and `nvidia-smi` when available

## Status

The repository is intended as a focused public release of the SNN components of the broader project. It is best read as an experimental and methodological contribution rather than a complete end-to-end production fraud system.
