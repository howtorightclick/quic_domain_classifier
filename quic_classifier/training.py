"""Shared training and calibration utilities for QUIC classifiers.

This module contains dataset-independent model construction used by research
pipelines and ablation studies.  Corpus discovery, extraction, caching, and
report generation remain outside the release package.
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedShuffleSplit

from pipelines.features import SESSION_FEATURE_NAMES
from quic_classifier.final_classifier import candidate_probability, confidence_margin


DEFENDED_MODES = ("buflo", "cs-buflo", "front", "tamaraw", "wtf-pad")
EXPANDED_FEATURES = (
    "server_handshake_1rtt_coalesced",
    "server_handshake_1rtt_ordered_coalescing_count",
)


def _fit_rf(values, labels, seed, trees, jobs):
    model = RandomForestClassifier(
        n_estimators=trees,
        max_features=0.6,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=seed,
        n_jobs=jobs,
    )
    model.fit(values, labels)
    return model


def _fit_hgb(values, labels, seed):
    model = HistGradientBoostingClassifier(
        learning_rate=0.07,
        max_iter=250,
        max_leaf_nodes=7,
        min_samples_leaf=10,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=seed,
    )
    model.fit(values, labels)
    return model


def _aligned_probability(model, values, classes):
    if not np.array_equal(model.classes_, classes):
        raise ValueError("fitted estimator class order mismatch")
    return model.predict_proba(values)


def _pair_probability(rf, hgb, core, augmented, classes):
    return 0.6 * _aligned_probability(rf, core, classes) + 0.4 * _aligned_probability(
        hgb, augmented, classes
    )


def _confusion_clusters(truth, prediction, classes, cluster_size=5):
    matrix = confusion_matrix(truth, prediction, labels=classes).astype(float)
    totals = matrix.sum(axis=1, keepdims=True)
    conditional = np.divide(
        matrix, totals, out=np.zeros_like(matrix), where=totals != 0
    )
    similarity = conditional + conditional.T
    np.fill_diagonal(similarity, 0.0)
    remaining = list(range(len(classes)))
    groups = []
    while remaining:
        if len(remaining) > 1:
            pairs = [
                (similarity[a, b], -a, -b, a, b)
                for offset, a in enumerate(remaining)
                for b in remaining[offset + 1 :]
            ]
            _, _, _, first, second = max(pairs)
            group = [first, second]
        else:
            group = [remaining[0]]
        remaining = [item for item in remaining if item not in group]
        while remaining and len(group) < cluster_size:
            scored = [
                (
                    sum(similarity[item, member] for member in group),
                    -item,
                    item,
                )
                for item in remaining
            ]
            item = max(scored)[2]
            group.append(item)
            remaining.remove(item)
        groups.append(tuple(sorted(classes[index] for index in group)))
    return groups


def _fit_specialists(groups, core, augmented, labels, seed, trees, jobs):
    specialists = []
    for number, group in enumerate(groups):
        local_classes = np.asarray(sorted(group))
        selected = np.isin(labels, local_classes)
        print(
            json.dumps(
                {
                    "stage": "fit_specialist",
                    "cluster": number,
                    "classes": len(group),
                    "samples": int(selected.sum()),
                }
            ),
            flush=True,
        )
        specialists.append(
            {
                "classes": local_classes.tolist(),
                "rf": _fit_rf(
                    core[selected], labels[selected], seed + number, trees, jobs
                ),
                "hgb": _fit_hgb(
                    augmented[selected], labels[selected], seed + 100 + number
                ),
            }
        )
    return specialists


def _hierarchical_probability(flat, specialists, core, augmented, classes):
    positions = {label: index for index, label in enumerate(classes)}
    result = np.zeros_like(flat)
    for specialist in specialists:
        local_classes = np.asarray(specialist["classes"])
        indices = np.asarray([positions[label] for label in local_classes])
        mass = flat[:, indices].sum(axis=1)
        conditional = _pair_probability(
            specialist["rf"],
            specialist["hgb"],
            core,
            augmented,
            local_classes,
        )
        result[:, indices] = mass[:, None] * conditional
    return result


def _select_core_gate(flat, hierarchy, truth, classes):
    margins = confidence_margin(flat)
    thresholds = sorted(
        set([0.0, *np.quantile(margins, [0.1, 0.25, 0.5, 0.75, 0.9]), 1.0])
    )
    records = []
    for threshold in thresholds:
        selected = margins <= threshold
        for weight in (0.25, 0.5, 0.75, 1.0):
            probability = flat.copy()
            probability[selected] = (
                (1.0 - weight) * flat[selected] + weight * hierarchy[selected]
            )
            metrics = _score(truth, classes[probability.argmax(axis=1)])
            records.append(
                {
                    "threshold": float(threshold),
                    "hierarchy_weight": float(weight),
                    "gated_fraction": float(selected.mean()),
                    **metrics,
                }
            )
    best = max(
        records,
        key=lambda row: (
            row["balanced_accuracy"],
            row["macro_f1"],
            -row["gated_fraction"],
            -row["hierarchy_weight"],
        ),
    )
    return best, records


def _apply_core_gate(flat, hierarchy, gate):
    selected = confidence_margin(flat) <= gate["threshold"]
    result = flat.copy()
    result[selected] = (
        (1.0 - gate["hierarchy_weight"]) * flat[selected]
        + gate["hierarchy_weight"] * hierarchy[selected]
    )
    return result


def _score(truth, prediction):
    return {
        "samples": int(len(truth)),
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, average="macro")),
    }


def _select_branch(core, branch, truth, classes, target=0.90):
    margins = confidence_margin(core)
    records = []
    for quantile in (0.25, 0.5, 0.75, 1.0):
        threshold = float(np.quantile(margins, quantile))
        gated_fraction = float(np.mean(margins <= threshold))
        for top_k in (3, 5, 7, 10):
            for step in range(21):
                weight = step * 0.025
                probability = candidate_probability(
                    core, branch, weight, top_k, threshold
                )
                metrics = _score(truth, classes[probability.argmax(axis=1)])
                records.append(
                    {
                        "branch_weight": float(weight),
                        "core_weight": float(1.0 - weight),
                        "top_k": int(top_k),
                        "gate_quantile": float(quantile),
                        "margin_threshold": threshold,
                        "calibration_gated_fraction": gated_fraction,
                        "effective_branch_exposure": float(
                            weight * gated_fraction
                        ),
                        **metrics,
                    }
                )
    feasible = [row for row in records if row["balanced_accuracy"] >= target]
    if feasible:
        selected = min(
            feasible,
            key=lambda row: (
                row["effective_branch_exposure"],
                row["calibration_gated_fraction"],
                row["branch_weight"],
                row["top_k"],
                -row["balanced_accuracy"],
            ),
        )
    else:
        selected = max(
            records,
            key=lambda row: (
                row["balanced_accuracy"],
                row["macro_f1"],
                -row["effective_branch_exposure"],
            ),
        )
    return selected, records, bool(feasible)


def _preprocessing(session, fit_rows, template):
    fit = session[fit_rows].astype(np.float64, copy=False)
    observed = np.isfinite(fit)
    medians = np.nanmedian(fit, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    mask_indices = np.flatnonzero(np.any(~observed, axis=0)).tolist()
    session_columns = list(SESSION_FEATURE_NAMES) + [
        f"{SESSION_FEATURE_NAMES[index]}__observed" for index in mask_indices
    ]
    positions = {name: index for index, name in enumerate(SESSION_FEATURE_NAMES)}
    expanded_indices = [positions[name] for name in EXPANDED_FEATURES]
    expanded_fit = fit[:, expanded_indices]
    expanded_observed = np.isfinite(expanded_fit)
    expanded_medians = np.nanmedian(expanded_fit, axis=0)
    expanded_medians = np.where(np.isfinite(expanded_medians), expanded_medians, 0.0)
    expanded_masks = np.flatnonzero(np.any(~expanded_observed, axis=0)).tolist()
    expanded_columns = list(EXPANDED_FEATURES) + [
        f"{EXPANDED_FEATURES[index]}__observed" for index in expanded_masks
    ]
    result = dict(template)
    result.update(
        {
            "session_input_features": list(SESSION_FEATURE_NAMES),
            "session_medians": medians.tolist(),
            "session_observation_mask_indices": mask_indices,
            "session_matrix_columns": session_columns,
            "expanded_feature_names": list(EXPANDED_FEATURES),
            "expanded_medians": expanded_medians.tolist(),
            "expanded_observation_mask_indices": expanded_masks,
            "expanded_matrix_columns": expanded_columns,
            "imputation_fit_mode": "undefended",
            "imputation_fit_samples": int(len(fit_rows)),
        }
    )
    return result


def _split_undefended(indices, labels, seed):
    first = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    design_rel, remainder_rel = next(
        first.split(np.zeros(len(indices)), labels[indices])
    )
    design = indices[design_rel]
    remainder = indices[remainder_rel]
    second = StratifiedShuffleSplit(n_splits=1, train_size=0.2, random_state=seed + 1)
    cluster_rel, evaluation_rel = next(
        second.split(np.zeros(len(remainder)), labels[remainder])
    )
    cluster = remainder[cluster_rel]
    evaluation = remainder[evaluation_rel]
    third = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 2)
    calibration_rel, test_rel = next(
        third.split(np.zeros(len(evaluation)), labels[evaluation])
    )
    return design, cluster, evaluation[calibration_rel], evaluation[test_rel]
