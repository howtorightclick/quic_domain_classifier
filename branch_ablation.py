"""Retrained leave-one-feature-group-out ablation for both final branches.

Every variant is trained from scratch using only undefended traffic. The
robust branch rebuilds its five-seed router ensemble, confusion clusters,
specialists, and calibration gate. The full-session HGB is also refit after
removing each session feature group. An untouched undefended split and every
defended row are used only for final reporting.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sqlite3
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

warnings.filterwarnings(
    "ignore",
    message=r"`sklearn\.utils\.parallel\.delayed` should be used.*",
    category=UserWarning,
)

from pipelines.features import SESSION_FEATURE_NAMES
from quic_classifier.final_classifier import (
    RAW_CORE_FEATURES,
    augmented_matrix,
    core_matrix,
    load_artifact,
    session_matrix,
)
from quic_classifier.training import (
    DEFENDED_MODES,
    _aligned_probability,
    _apply_core_gate,
    _confusion_clusters,
    _fit_hgb,
    _fit_rf,
    _fit_specialists,
    _hierarchical_probability,
    _preprocessing,
    _score,
    _select_core_gate,
    _split_undefended,
)


DEFAULT_CACHE = Path("results/full-120k-rerun/features.sqlite3")
DEFAULT_ARTIFACT = Path("results/full-120k-rerun/finalized-classifier.pkl.gz")
DEFAULT_MANIFEST = Path("results/full-120k-rerun/full-session-features.csv")
DEFAULT_OUTPUT = Path("results/full-120k-rerun/branch-ablation")
DEFAULT_SEED = 20261201

ROBUST_GROUPS = {
    "datagram_and_coalescing_envelope": (
        "long_datagrams",
        "coalesced_max",
    ),
    "client_initial_volume": (
        "c_initial_count",
        "c_initial_bytes",
        "c_initial_first_len",
    ),
    "client_initial_cid_and_token_lengths": (
        "c_initial_dcil",
        "c_initial_scil",
        "c_initial_token",
    ),
    "server_initial_volume": (
        "s_initial_count",
        "s_initial_bytes",
        "s_initial_first_len",
    ),
    "server_initial_timing": ("s_initial_first_time",),
    "server_initial_cid_and_token_lengths": (
        "s_initial_dcil",
        "s_initial_scil",
        "s_initial_token",
    ),
    "client_handshake_volume": (
        "c_handshake_count",
        "c_handshake_bytes",
    ),
    "server_handshake_volume": (
        "s_handshake_count",
        "s_handshake_bytes",
    ),
    "handshake_1rtt_coalescing_augmentation": (
        "server_handshake_1rtt_coalesced",
        "server_handshake_1rtt_ordered_coalescing_count",
    ),
}


def _load_cache(path: Path):
    fields = ("sample_id", "hostname", "mode", *RAW_CORE_FEATURES, "session")
    connection = sqlite3.connect(path)
    try:
        records = connection.execute(
            f"SELECT {','.join(fields)} FROM features ORDER BY sample_id"
        ).fetchall()
    finally:
        connection.close()
    labels = np.asarray([row[1] for row in records])
    modes = np.asarray([row[2] for row in records])
    raw_core = np.asarray([row[3:-1] for row in records], dtype=np.float32)
    raw_session = np.vstack(
        [
            np.frombuffer(row[-1], dtype="<f4", count=len(SESSION_FEATURE_NAMES))
            for row in records
        ]
    ).astype(np.float32)
    return labels, modes, raw_core, raw_session


def _session_groups(path: Path) -> dict[str, list[int]]:
    groups: defaultdict[str, list[int]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            groups[row["feature_group"]].append(int(row["raw_feature_index"]))
    indices = sorted(index for group in groups.values() for index in group)
    if indices != list(range(len(SESSION_FEATURE_NAMES))):
        raise ValueError("session manifest does not cover SESSION_FEATURE_NAMES")
    return dict(groups)


def _evaluation_metrics(
    labels: np.ndarray,
    modes: np.ndarray,
    heldout: np.ndarray,
    defended: np.ndarray,
    heldout_prediction: np.ndarray,
    defended_prediction: np.ndarray,
) -> dict[str, Any]:
    result = {
        "heldout_undefended": _score(labels[heldout], heldout_prediction),
        "combined_defended": _score(labels[defended], defended_prediction),
    }
    defended_modes = modes[defended]
    defended_labels = labels[defended]
    for mode in DEFENDED_MODES:
        selected = defended_modes == mode
        result[mode] = _score(
            defended_labels[selected], defended_prediction[selected]
        )
    return result


def _core_dependencies(column: str) -> set[str]:
    if column == "s_initial_mean_length":
        return {"s_initial_count", "s_initial_bytes"}
    if column == "s_handshake_mean_length":
        return {"s_handshake_count", "s_handshake_bytes"}
    if "__stable_copy_" in column:
        return {column.split("__stable_copy_", 1)[0]}
    return {column}


def _robust_views(
    full_core: np.ndarray,
    full_augmented: np.ndarray,
    core_columns: list[str],
    group: str | None,
):
    removed = set() if group is None else set(ROBUST_GROUPS[group])
    expanded_group = group == "handshake_1rtt_coalescing_augmentation"
    keep = [
        index
        for index, column in enumerate(core_columns)
        if not (_core_dependencies(column) & removed)
    ]
    core = full_core[:, keep]
    additions = full_augmented[:, len(core_columns) :]
    augmented = core if expanded_group else np.column_stack((core, additions))
    return core.astype(np.float32, copy=False), augmented.astype(np.float32, copy=False)


def _session_keep_columns(
    group_indices: list[int] | None,
    mask_indices: list[int],
) -> list[int]:
    removed = set(group_indices or [])
    keep = [index for index in range(len(SESSION_FEATURE_NAMES)) if index not in removed]
    keep.extend(
        len(SESSION_FEATURE_NAMES) + position
        for position, raw_index in enumerate(mask_indices)
        if raw_index not in removed
    )
    return keep


def _checkpoint_path(output: Path, branch: str, group: str | None) -> Path:
    name = "baseline" if group is None else group
    return output / "checkpoints" / f"{branch}--{name}.json"


def _read_checkpoint(output: Path, branch: str, group: str | None):
    path = _checkpoint_path(output, branch, group)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_checkpoint(
    output: Path, branch: str, group: str | None, record: dict[str, Any]
) -> None:
    path = _checkpoint_path(output, branch, group)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _ensemble_probability(models, values, classes):
    return np.mean(
        [_aligned_probability(model, values, classes) for model in models], axis=0
    )


def _fit_robust_variant(
    group: str | None,
    core: np.ndarray,
    augmented: np.ndarray,
    labels: np.ndarray,
    modes: np.ndarray,
    classes: np.ndarray,
    design: np.ndarray,
    cluster: np.ndarray,
    calibration: np.ndarray,
    heldout: np.ndarray,
    defended: np.ndarray,
    jobs: int,
) -> dict[str, Any]:
    label = "baseline" if group is None else group
    router_rfs = []
    router_hgbs = []
    for offset in range(5):
        print(
            json.dumps(
                {"stage": "fit_robust_router", "variant": label, "seed": offset + 1}
            ),
            flush=True,
        )
        router_rfs.append(
            _fit_rf(core[design], labels[design], 20262125 + offset, 700, jobs)
        )
        router_hgbs.append(
            _fit_hgb(augmented[design], labels[design], 20261126 + offset)
        )

    def flat(rows):
        return 0.6 * _ensemble_probability(router_rfs, core[rows], classes) + 0.4 * _ensemble_probability(
            router_hgbs, augmented[rows], classes
        )

    cluster_flat = flat(cluster)
    groups = _confusion_clusters(
        labels[cluster], classes[cluster_flat.argmax(axis=1)], classes
    )
    specialists = _fit_specialists(
        groups,
        core[design],
        augmented[design],
        labels[design],
        20263126,
        500,
        jobs,
    )
    calibration_flat = flat(calibration)
    calibration_hierarchy = _hierarchical_probability(
        calibration_flat,
        specialists,
        core[calibration],
        augmented[calibration],
        classes,
    )
    gate, _ = _select_core_gate(
        calibration_flat, calibration_hierarchy, labels[calibration], classes
    )
    heldout_flat = flat(heldout)
    heldout_hierarchy = _hierarchical_probability(
        heldout_flat, specialists, core[heldout], augmented[heldout], classes
    )
    heldout_probability = _apply_core_gate(heldout_flat, heldout_hierarchy, gate)
    defended_flat = flat(defended)
    defended_hierarchy = _hierarchical_probability(
        defended_flat, specialists, core[defended], augmented[defended], classes
    )
    defended_probability = _apply_core_gate(defended_flat, defended_hierarchy, gate)
    metrics = _evaluation_metrics(
        labels,
        modes,
        heldout,
        defended,
        classes[heldout_probability.argmax(axis=1)],
        classes[defended_probability.argmax(axis=1)],
    )
    return {
        "group": group,
        "removed_features": [] if group is None else list(ROBUST_GROUPS[group]),
        "retained_core_columns": int(core.shape[1]),
        "retained_augmented_columns": int(augmented.shape[1]),
        "clusters": [list(values) for values in groups],
        "gate": gate,
        "metrics": metrics,
    }


def _fit_session_variant(
    group: str | None,
    values: np.ndarray,
    keep: list[int],
    labels: np.ndarray,
    modes: np.ndarray,
    classes: np.ndarray,
    design: np.ndarray,
    heldout: np.ndarray,
    defended: np.ndarray,
) -> dict[str, Any]:
    label = "baseline" if group is None else group
    print(json.dumps({"stage": "fit_session", "variant": label}), flush=True)
    model = _fit_hgb(values[design][:, keep], labels[design], 20264129)
    heldout_probability = _aligned_probability(model, values[heldout][:, keep], classes)
    defended_probability = _aligned_probability(model, values[defended][:, keep], classes)
    metrics = _evaluation_metrics(
        labels,
        modes,
        heldout,
        defended,
        classes[heldout_probability.argmax(axis=1)],
        classes[defended_probability.argmax(axis=1)],
    )
    return {
        "group": group,
        "removed_raw_feature_indices": [],
        "retained_model_columns": len(keep),
        "metrics": metrics,
    }


def _add_deltas(record: dict[str, Any], baseline: dict[str, Any]):
    result = json.loads(json.dumps(record))
    for cohort, metric in result["metrics"].items():
        reference = baseline["metrics"][cohort]
        for name in ("accuracy", "balanced_accuracy", "macro_f1"):
            metric[f"{name}_delta"] = metric[name] - reference[name]
    return result


def _write_report(result: dict[str, Any], path: Path) -> None:
    lines = [
        "# Retrained robust-core and full-session branch ablation",
        "",
        "Every baseline and leave-one-group-out variant was trained from scratch using only the 10,000-session undefended design partition. Robust variants also rebuilt their five-seed router ensemble, confusion clusters, specialists, and gate using separate undefended cluster and calibration partitions.",
        "",
        "The 4,000-session undefended holdout and all 100,000 defended sessions were untouched by fitting and selection.",
        "",
    ]
    cohorts = ("heldout_undefended", "combined_defended", *DEFENDED_MODES)
    for branch, title in (("robust_core", "Robust core"), ("full_session", "Full-session branch")):
        baseline = result[branch]["baseline"]["metrics"]
        lines.extend(
            [
                f"## {title}",
                "",
                "### Retrained baseline",
                "",
                "| Cohort | Accuracy | Balanced accuracy | Macro F1 |",
                "|---|---:|---:|---:|",
            ]
        )
        for cohort in cohorts:
            metric = baseline[cohort]
            lines.append(
                f'| {cohort} | {metric["accuracy"]:.4f} | {metric["balanced_accuracy"]:.4f} | {metric["macro_f1"]:.4f} |'
            )
        lines.extend(
            [
                "",
                "### Retrained leave-one-group-out variants",
                "",
                "| Removed group | Features | Undefended accuracy | Δ undefended | Defended accuracy | Δ defended | WTF-PAD accuracy | Δ WTF-PAD |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        variants = sorted(
            result[branch]["ablations"],
            key=lambda row: row["metrics"]["combined_defended"]["accuracy_delta"],
        )
        for row in variants:
            removed = row.get("removed_features", row.get("removed_raw_feature_indices", []))
            undefended = row["metrics"]["heldout_undefended"]
            defended = row["metrics"]["combined_defended"]
            wtfpad = row["metrics"]["wtf-pad"]
            lines.append(
                f'| {row["group"]} | {len(removed)} | {undefended["accuracy"]:.4f} | {undefended["accuracy_delta"]:+.4f} | {defended["accuracy"]:.4f} | {defended["accuracy_delta"]:+.4f} | {wtfpad["accuracy"]:.4f} | {wtfpad["accuracy_delta"]:+.4f} |'
            )
        lines.append("")
    lines.extend(
        [
            "## Validity boundary",
            "",
            "- Defended labels were used only for final reporting.",
            "- Each ablation has its own independently fitted model and, for the robust branch, independently calibrated hierarchy.",
            "- Comparing many variants on the same defended test set is exploratory; selecting a production change from these defended deltas requires confirmation on a new cohort.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(
    cache: Path,
    artifact_path: Path,
    manifest: Path,
    output: Path,
    seed: int,
    jobs: int,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    labels, modes, raw_core, raw_session = _load_cache(cache)
    if len(labels) != 120_000:
        raise ValueError(f"expected 120000 rows; found {len(labels)}")
    undefended = np.flatnonzero(modes == "undefended")
    defended = np.flatnonzero(np.isin(modes, DEFENDED_MODES))
    classes = np.unique(labels[undefended])
    design, cluster, calibration, heldout = _split_undefended(
        undefended, labels, seed
    )
    template = load_artifact(artifact_path)["preprocessing"]
    preprocessing = _preprocessing(raw_session, design, template)
    full_core = core_matrix(raw_core, preprocessing)
    full_augmented = augmented_matrix(full_core, raw_session, preprocessing)
    full_session = session_matrix(raw_session, preprocessing)
    core_columns = list(preprocessing["core_matrix_columns"])
    session_groups = _session_groups(manifest)

    robust_records = []
    for group in (None, *ROBUST_GROUPS):
        record = _read_checkpoint(output, "robust_core", group)
        if record is None:
            core, augmented = _robust_views(
                full_core, full_augmented, core_columns, group
            )
            record = _fit_robust_variant(
                group,
                core,
                augmented,
                labels,
                modes,
                classes,
                design,
                cluster,
                calibration,
                heldout,
                defended,
                jobs,
            )
            _write_checkpoint(output, "robust_core", group, record)
            del core, augmented
            gc.collect()
        else:
            print(
                json.dumps(
                    {"stage": "resume_checkpoint", "branch": "robust_core", "group": group}
                ),
                flush=True,
            )
        robust_records.append(record)

    session_records = []
    mask_indices = list(preprocessing["session_observation_mask_indices"])
    for group in (None, *session_groups):
        record = _read_checkpoint(output, "full_session", group)
        if record is None:
            indices = None if group is None else session_groups[group]
            keep = _session_keep_columns(indices, mask_indices)
            record = _fit_session_variant(
                group,
                full_session,
                keep,
                labels,
                modes,
                classes,
                design,
                heldout,
                defended,
            )
            if indices is not None:
                record["removed_raw_feature_indices"] = indices
            _write_checkpoint(output, "full_session", group, record)
            gc.collect()
        else:
            print(
                json.dumps(
                    {"stage": "resume_checkpoint", "branch": "full_session", "group": group}
                ),
                flush=True,
            )
        session_records.append(record)

    robust_baseline = robust_records[0]
    session_baseline = session_records[0]
    result = {
        "schema_version": 2,
        "study": "retrained_leave_one_feature_group_out",
        "artifact_architecture_source": str(artifact_path),
        "cache": str(cache),
        "protocol": {
            "estimators_retrained_for_every_ablation": True,
            "training_modes": ["undefended"],
            "defended_labels_used_for_fitting_or_selection": False,
            "seed": seed,
            "split_samples": {
                "design_training": len(design),
                "cluster_construction": len(cluster),
                "calibration": len(calibration),
                "heldout_undefended": len(heldout),
                "defended_reporting": len(defended),
            },
            "robust_router_seeds": 5,
        },
        "robust_core": {
            "baseline": robust_baseline,
            "ablations": [
                _add_deltas(record, robust_baseline) for record in robust_records[1:]
            ],
        },
        "full_session": {
            "baseline": session_baseline,
            "ablations": [
                _add_deltas(record, session_baseline) for record in session_records[1:]
            ],
        },
    }
    (output / "ablation-results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_report(result, output / "REPORT.md")
    print(json.dumps({"stage": "complete", "output": str(output)}), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()
    run(args.cache, args.artifact, args.manifest, args.output, args.seed, args.jobs)


if __name__ == "__main__":
    main()
