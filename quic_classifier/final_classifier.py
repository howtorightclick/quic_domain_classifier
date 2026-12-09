"""Standalone inference and evaluation for the finalized QUIC classifier.

This module deliberately has no dependency on ``experiments/`` or on the
project's historical model-search code.  It contains the exact preprocessing
and probability composition used by the target-constrained session branch.

The consolidated schema-v2 artifact stores all fitted estimators together
with the training-set medians and observation-mask layout needed to transform
new feature rows.  Input remains feature-level: one 19-column long-header row
and one 213-column session row per QUIC connection.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


DEFAULT_ARTIFACT = Path(
    "results/target-constrained-session-branch/finalized-classifier.pkl.gz"
)
DEFAULT_CORE_CACHE = Path("results/rfc-quic-full-corpus/features.sqlite3")
DEFAULT_SESSION_CACHE = Path(
    "results/rfc-quic-expanded-experiments/expanded-features.sqlite3"
)

DEFENDED_MODES = ("buflo", "cs-buflo", "front", "tamaraw")
RAW_CORE_FEATURES = (
    "long_datagrams",
    "coalesced_max",
    "c_initial_count",
    "c_initial_bytes",
    "c_initial_first_len",
    "c_initial_dcil",
    "c_initial_scil",
    "c_initial_token",
    "s_initial_count",
    "s_initial_bytes",
    "s_initial_first_len",
    "s_initial_first_time",
    "s_initial_dcil",
    "s_initial_scil",
    "s_initial_token",
    "c_handshake_count",
    "c_handshake_bytes",
    "s_handshake_count",
    "s_handshake_bytes",
)
STABLE_SERVER_FEATURES = (
    "s_initial_count",
    "s_initial_bytes",
    "s_initial_first_len",
    "s_handshake_count",
    "s_handshake_bytes",
)
RATIO_FEATURES = ("s_initial_mean_length", "s_handshake_mean_length")


def load_artifact(path: Path | str = DEFAULT_ARTIFACT) -> dict[str, Any]:
    """Load and validate a consolidated classifier artifact."""
    with gzip.open(Path(path), "rb") as source:
        artifact = pickle.load(source)
    if artifact.get("model") != "target_constrained_session_branch":
        raise ValueError("not a target-constrained session-branch artifact")
    if artifact.get("schema_version") != 2 or "preprocessing" not in artifact:
        raise ValueError(
            "artifact is not consolidated; run the consolidate command first"
        )
    return artifact


def _as_matrix(values: np.ndarray, columns: int, name: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2 or matrix.shape[1] != columns:
        raise ValueError(
            f"{name} must have shape (rows, {columns}); got {matrix.shape}"
        )
    return matrix


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator != 0,
    )


def core_matrix(raw: np.ndarray, preprocessing: dict[str, Any]) -> np.ndarray:
    """Build the frozen 31-column robust long-header matrix."""
    names = tuple(preprocessing["raw_core_features"])
    if names != RAW_CORE_FEATURES:
        raise ValueError("artifact raw-core schema is unsupported")
    raw_values = _as_matrix(raw, len(names), "raw core matrix")
    values = raw_values.copy()
    if not np.isfinite(raw_values).all():
        raise ValueError("raw core matrix contains a non-finite value")
    positions = {name: index for index, name in enumerate(names)}
    byte_quantum = float(preprocessing["byte_quantum"])
    timing_quantum = float(preprocessing["timing_quantum"])
    for name in ("c_initial_bytes", "c_initial_first_len"):
        index = positions[name]
        values[:, index] = np.round(values[:, index] / byte_quantum) * byte_quantum
    timing = positions["s_initial_first_time"]
    values[:, timing] = (
        np.round(values[:, timing] / timing_quantum) * timing_quantum
    )

    stable = values[:, [positions[name] for name in STABLE_SERVER_FEATURES]]
    copies = int(preprocessing["stable_server_extra_copies"])

    # The selected mean-length ratios use separately quantized byte totals,
    # exactly matching the finalized experiment's preprocessing.
    server_initial_bytes = raw_values[:, positions["s_initial_bytes"]].astype(
        np.float64
    )
    server_handshake_bytes = raw_values[:, positions["s_handshake_bytes"]].astype(
        np.float64
    )
    server_initial_bytes = (
        np.round(server_initial_bytes / byte_quantum) * byte_quantum
    )
    server_handshake_bytes = (
        np.round(server_handshake_bytes / byte_quantum) * byte_quantum
    )
    ratios = np.column_stack(
        (
            _safe_ratio(
                server_initial_bytes,
                raw_values[:, positions["s_initial_count"]],
            ),
            _safe_ratio(
                server_handshake_bytes,
                raw_values[:, positions["s_handshake_count"]],
            ),
        )
    )
    result = np.column_stack([values] + [stable] * copies + [ratios]).astype(
        np.float32
    )
    expected = len(preprocessing["core_matrix_columns"])
    if result.shape[1] != expected:
        raise ValueError(
            f"core preprocessing produced {result.shape[1]} columns; expected {expected}"
        )
    return result


def _imputed_matrix(
    raw: np.ndarray,
    input_names: list[str],
    selected_names: list[str],
    medians: list[float],
    observation_mask_indices: list[int],
    expected_columns: list[str],
    matrix_name: str,
) -> np.ndarray:
    values = _as_matrix(raw, len(input_names), matrix_name)
    positions = {name: index for index, name in enumerate(input_names)}
    missing = [name for name in selected_names if name not in positions]
    if missing:
        raise ValueError(f"artifact references unknown {matrix_name} fields: {missing}")
    selected = values[:, [positions[name] for name in selected_names]]
    observed = np.isfinite(selected)
    median_values = np.asarray(medians, dtype=np.float64)
    if median_values.shape != (len(selected_names),):
        raise ValueError(f"invalid {matrix_name} median vector")
    selected = np.where(observed, selected, median_values)
    pieces = [selected.astype(np.float32)]
    if observation_mask_indices:
        pieces.append(
            observed[:, np.asarray(observation_mask_indices, dtype=int)].astype(
                np.float32
            )
        )
    result = np.column_stack(pieces).astype(np.float32)
    if result.shape[1] != len(expected_columns):
        raise ValueError(
            f"{matrix_name} preprocessing produced {result.shape[1]} columns; "
            f"expected {len(expected_columns)}"
        )
    if not np.isfinite(result).all():
        raise ValueError(f"{matrix_name} preprocessing produced non-finite values")
    return result


def session_matrix(raw_session: np.ndarray, preprocessing: dict[str, Any]) -> np.ndarray:
    """Build the frozen 314-column full-session branch matrix."""
    return _imputed_matrix(
        raw_session,
        preprocessing["session_input_features"],
        preprocessing["session_input_features"],
        preprocessing["session_medians"],
        preprocessing["session_observation_mask_indices"],
        preprocessing["session_matrix_columns"],
        "raw session matrix",
    )


def augmented_matrix(
    core: np.ndarray, raw_session: np.ndarray, preprocessing: dict[str, Any]
) -> np.ndarray:
    """Build the core model's frozen 33-column HGB matrix."""
    additions = _imputed_matrix(
        raw_session,
        preprocessing["session_input_features"],
        preprocessing["expanded_feature_names"],
        preprocessing["expanded_medians"],
        preprocessing["expanded_observation_mask_indices"],
        preprocessing["expanded_matrix_columns"],
        "expanded session matrix",
    )
    return np.column_stack((core, additions)).astype(np.float32)


def aligned_probability(model: Any, values: np.ndarray, classes: np.ndarray) -> np.ndarray:
    if not np.array_equal(model.classes_, classes):
        raise ValueError("model class order mismatch")
    return model.predict_proba(values)


def _pair_probability(
    rf: Any,
    hgb: Any,
    core: np.ndarray,
    augmented: np.ndarray,
    classes: np.ndarray,
    weights: dict[str, float],
) -> np.ndarray:
    return (
        weights["random_forest"] * aligned_probability(rf, core, classes)
        + weights["hist_gradient_boosting"]
        * aligned_probability(hgb, augmented, classes)
    )


def _hierarchical_probability(
    flat: np.ndarray,
    core_model: dict[str, Any],
    core: np.ndarray,
    augmented: np.ndarray,
    classes: np.ndarray,
) -> np.ndarray:
    positions = {label: index for index, label in enumerate(classes)}
    result = np.zeros_like(flat)
    weights = core_model["router_weights"]
    for specialist in core_model["specialists"]:
        local_classes = np.asarray(specialist["classes"])
        indices = np.asarray([positions[label] for label in local_classes])
        mass = flat[:, indices].sum(axis=1)
        if len(local_classes) == 1:
            conditional = np.ones((len(flat), 1), dtype=float)
        else:
            conditional = _pair_probability(
                specialist["rf"],
                specialist["hgb"],
                core,
                augmented,
                local_classes,
                weights,
            )
        result[:, indices] = mass[:, None] * conditional
    return result


def confidence_margin(probability: np.ndarray) -> np.ndarray:
    if probability.ndim != 2 or probability.shape[1] < 2:
        raise ValueError("probability matrix must contain at least two classes")
    largest = np.partition(probability, -2, axis=1)[:, -2:]
    return largest[:, 1] - largest[:, 0]


def core_probability(
    core_model: dict[str, Any], core: np.ndarray, augmented: np.ndarray
) -> np.ndarray:
    classes = np.asarray(core_model["classes"])
    weights = core_model["router_weights"]
    flat = (
        weights["random_forest"]
        * np.mean(
            [
                aligned_probability(model, core, classes)
                for model in core_model["router_random_forests"]
            ],
            axis=0,
        )
        + weights["hist_gradient_boosting"]
        * np.mean(
            [
                aligned_probability(model, augmented, classes)
                for model in core_model["router_hist_gradient_boosting"]
            ],
            axis=0,
        )
    )
    hierarchy = _hierarchical_probability(
        flat, core_model, core, augmented, classes
    )
    gate = core_model["gate"]
    selected = confidence_margin(flat) <= gate["threshold"]
    result = flat.copy()
    result[selected] = (
        (1.0 - gate["hierarchy_weight"]) * flat[selected]
        + gate["hierarchy_weight"] * hierarchy[selected]
    )
    return result


def constrain_to_core_top_k(
    core: np.ndarray, branch: np.ndarray, top_k: int
) -> np.ndarray:
    if core.shape != branch.shape:
        raise ValueError("core and branch probability shapes differ")
    if not 1 <= top_k <= core.shape[1]:
        raise ValueError("top_k must be within the class count")
    indices = np.argpartition(core, -top_k, axis=1)[:, -top_k:]
    constrained = np.zeros_like(branch)
    rows = np.arange(len(branch))[:, None]
    constrained[rows, indices] = branch[rows, indices]
    totals = constrained.sum(axis=1, keepdims=True)
    return np.divide(
        constrained,
        totals,
        out=np.zeros_like(constrained),
        where=totals != 0,
    )


def candidate_probability(
    core: np.ndarray,
    branch: np.ndarray,
    weight: float,
    top_k: int,
    margin_threshold: float,
) -> np.ndarray:
    constrained = constrain_to_core_top_k(core, branch, top_k)
    blended = (1.0 - weight) * core + weight * constrained
    gated = confidence_margin(core) <= margin_threshold
    return np.where(gated[:, None], blended, core)


class FinalizedQuicClassifier:
    """Feature-level predictor backed by the consolidated artifact."""

    def __init__(self, artifact: dict[str, Any]):
        if artifact.get("schema_version") != 2:
            raise ValueError("FinalizedQuicClassifier requires schema version 2")
        self.artifact = artifact
        self.classes_ = np.asarray(artifact["classes"])

    @classmethod
    def load(cls, path: Path | str = DEFAULT_ARTIFACT) -> "FinalizedQuicClassifier":
        return cls(load_artifact(path))

    def predict_proba(
        self, raw_core: np.ndarray, raw_session: np.ndarray
    ) -> np.ndarray:
        if len(raw_core) != len(raw_session):
            raise ValueError("core and session row counts differ")
        preprocessing = self.artifact["preprocessing"]
        core = core_matrix(raw_core, preprocessing)
        augmented = augmented_matrix(core, raw_session, preprocessing)
        session = session_matrix(raw_session, preprocessing)
        core_values = core_probability(self.artifact["core_model"], core, augmented)
        branch = aligned_probability(
            self.artifact["session_hgb"], session, self.classes_
        )
        return candidate_probability(
            core_values,
            branch,
            float(self.artifact["branch_weight"]),
            int(self.artifact["top_k"]),
            float(self.artifact["margin_threshold"]),
        )

    def predict(self, raw_core: np.ndarray, raw_session: np.ndarray) -> np.ndarray:
        probability = self.predict_proba(raw_core, raw_session)
        return self.classes_[probability.argmax(axis=1)]


def load_core_cache(path: Path | str) -> tuple[list[dict[str, str]], np.ndarray]:
    fields = ("sample_id", "hostname", "mode") + RAW_CORE_FEATURES
    connection = sqlite3.connect(Path(path))
    try:
        records = connection.execute(
            f"SELECT {','.join(fields)} FROM features ORDER BY sample_id"
        ).fetchall()
    finally:
        connection.close()
    metadata = [dict(zip(fields[:3], row[:3])) for row in records]
    raw = np.asarray([row[3:] for row in records], dtype=np.float32)
    return metadata, raw


def load_session_cache(
    path: Path | str, feature_count: int
) -> tuple[list[tuple[str, str, str]], np.ndarray]:
    connection = sqlite3.connect(Path(path))
    try:
        records = connection.execute(
            "SELECT sample_id, hostname, mode, session FROM features "
            "ORDER BY sample_id"
        ).fetchall()
    finally:
        connection.close()
    metadata = [row[:3] for row in records]
    values = np.vstack(
        [
            np.frombuffer(row[3], dtype="<f4", count=feature_count)
            for row in records
        ]
    ).astype(np.float32)
    return metadata, values


def verify_alignment(
    core_metadata: list[dict[str, str]],
    session_metadata: list[tuple[str, str, str]],
) -> None:
    expected = [
        (row["sample_id"], row["hostname"], row["mode"])
        for row in core_metadata
    ]
    if expected != session_metadata:
        raise ValueError("core and session caches are not row-aligned")


def metric_record(truth: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    return {
        "samples": int(len(truth)),
        "classes": int(len(set(truth.tolist()))),
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, average="macro")),
    }


def evaluate_cache(
    artifact_path: Path | str,
    core_cache: Path | str,
    session_cache: Path | str,
) -> dict[str, Any]:
    classifier = FinalizedQuicClassifier.load(artifact_path)
    metadata, raw_core = load_core_cache(core_cache)
    session_metadata, raw_session = load_session_cache(
        session_cache,
        len(classifier.artifact["preprocessing"]["session_input_features"]),
    )
    verify_alignment(metadata, session_metadata)
    truth = np.asarray([row["hostname"] for row in metadata])
    modes = np.asarray([row["mode"] for row in metadata])
    defended = np.isin(modes, DEFENDED_MODES)
    prediction = classifier.predict(raw_core[defended], raw_session[defended])
    result = {"combined": metric_record(truth[defended], prediction)}
    defended_modes = modes[defended]
    defended_truth = truth[defended]
    for mode in DEFENDED_MODES:
        selected = defended_modes == mode
        result[mode] = metric_record(
            defended_truth[selected], prediction[selected]
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    evaluate = commands.add_parser(
        "evaluate", help="evaluate defended cache rows with the standalone model"
    )
    evaluate.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    evaluate.add_argument("--core-cache", type=Path, default=DEFAULT_CORE_CACHE)
    evaluate.add_argument("--session-cache", type=Path, default=DEFAULT_SESSION_CACHE)

    args = parser.parse_args()
    if args.command == "evaluate":
        print(
            json.dumps(
                evaluate_cache(args.artifact, args.core_cache, args.session_cache),
                indent=2,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
