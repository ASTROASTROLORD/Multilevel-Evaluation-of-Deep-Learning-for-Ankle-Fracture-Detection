"""Cohort evaluation of annotated frozen predictions and patient-cluster intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from algorithm.patient_level.layer_2_lesion_localization import (
    fixed_threshold_patient_counts,
    match_annotated_images,
    summarize_fixed_threshold_localization,
)
from algorithm.patient_level.threshold_policy import validate_class_thresholds

from .category_specific_froc import operating_curve
from .five_lesion_states import FROZEN_CLASS_THRESHOLDS, analyze_lesion_states


IOU_THRESHOLDS = (0.50, 0.25)
FP_BUDGETS = (0.125, 0.25, 0.5, 1.0, 2.0)
PRIMARY_FP_BUDGET = 1.0


def _draw_weights(n_patients, replicates, seed):
    probabilities = np.full(n_patients, 1 / n_patients)
    return np.random.default_rng(seed).multinomial(n_patients, probabilities, size=replicates)


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan),
                     where=denominator > 0)


def _interval(draws):
    valid = draws[np.isfinite(draws)]
    return {
        "ci95": np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
        "valid_replicates": len(valid),
    }


def _wilson(successes, total):
    if not total:
        return None
    fraction = successes / total
    z = 1.959963984540054
    denominator = 1 + z * z / total
    center = (fraction + z * z / (2 * total)) / denominator
    half_width = z * np.sqrt((fraction * (1 - fraction) + z * z / (4 * total)) / total) / denominator
    return [float(max(0, center - half_width)), float(min(1, center + half_width))]


def _fixed_intervals(primary, relaxed, replicates, seed):
    patients = sorted(primary)
    positives = [p for p in patients if primary[p].reference_lesions]
    n_positive = len(positives)
    all_counts = np.asarray([(primary[p].false_positive_boxes, primary[p].images) for p in patients])
    all_draws = _draw_weights(len(patients), replicates, seed + 1000) @ all_counts
    intervals = {
        "false_positives_per_radiograph": _interval(_ratio(all_draws[:, 0], all_draws[:, 1])),
    }
    if n_positive:
        counts = np.asarray([
            (primary[p].recognized, primary[p].localized, relaxed[p].localized,
             primary[p].detected_lesions, primary[p].reference_lesions)
            for p in positives
        ])
        recognized, localized, loose, detected, lesions = (
            _draw_weights(n_positive, replicates, seed) @ counts
        ).T
    else:
        recognized = localized = loose = detected = lesions = np.array([])
    # The same positive-patient resamples provide both outcomes and their difference.
    intervals.update({
        "recognition_sensitivity": _interval(_ratio(recognized, n_positive)),
        "localization_sensitivity": _interval(_ratio(localized, n_positive)),
        "localization_sensitivity_iou25": _interval(_ratio(loose, n_positive)),
        "recognition_minus_localization": _interval(_ratio(recognized - localized, n_positive)),
        "lesion_sensitivity": _interval(_ratio(detected, lesions)),
    })
    tp = sum(primary[p].recognized for p in positives)
    if n_positive and tp in (0, n_positive):
        intervals["recognition_sensitivity"]["ci95"] = _wilson(tp, n_positive)
    tn = sum(not primary[p].reference_lesions and not primary[p].recognized for p in patients)
    intervals["specificity"] = {"ci95": _wilson(tn, len(patients) - n_positive)}
    return intervals


@dataclass
class _FrocScene:
    patients: list[str]
    image_counts: np.ndarray
    reference_counts: np.ndarray
    events: dict[float, list[tuple[float, int, int, int]]]


def _froc_scene(images, patient_counts):
    patients = sorted(patient_counts)
    indices = {patient: index for index, patient in enumerate(patients)}
    events = {}
    for iou in IOU_THRESHOLDS:
        events[iou] = [
            (score, indices[image["patient_id"]], tp, fp)
            for image, _, matches in match_annotated_images(images, iou)
            for score, tp, fp in matches
        ]
    return _FrocScene(
        patients,
        np.asarray([patient_counts[p].images for p in patients]),
        np.asarray([patient_counts[p].reference_lesions for p in patients]),
        events,
    )


def _froc_draws(data, iou, weights):
    values = data.events[iou]
    if not values:
        zeros = np.zeros(len(weights))
        return _ratio(zeros, weights @ data.reference_counts)
    scores, patient, matched, unmatched = map(np.asarray, zip(*values))
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(scores) - 1]
    patient_indices = patient[order].astype(int)
    matched = matched[order].astype(int)
    unmatched = unmatched[order].astype(int)

    sensitivities = []
    for start in range(0, len(weights), 128):
        batch = weights[start:start + 128]
        event_weights = batch[:, patient_indices]
        tp = np.cumsum(event_weights * matched, axis=1)[:, ends]
        fp = np.cumsum(event_weights * unmatched, axis=1)[:, ends]
        eligible = fp <= (batch @ data.image_counts)[:, None] * PRIMARY_FP_BUDGET
        best = np.where(eligible, tp, 0).max(axis=1)
        sensitivities.append(_ratio(best, batch @ data.reference_counts))
    return np.concatenate(sensitivities)


def _froc_points(data, iou):
    radiographs = int(data.image_counts.sum())
    lesions = int(data.reference_counts.sum())
    points = []
    curve = operating_curve(
        [(score, tp, fp) for score, _, tp, fp in data.events[iou]], lesions, radiographs,
    )
    for budget in FP_BUDGETS:
        # The initial curve point represents no boxes, including when scores reach 1.
        eligible = (row for row in curve[1:] if row[2] <= budget)
        point = max(eligible, key=lambda row: (row[1], -row[2], row[0]), default=None) if lesions else None
        if point is not None and point[1] == 0 and point[2] > 0:
            point = None
        cutoff, sensitivity, false_positives = point or (None, 0.0, 0.0)
        points.append({
            "budget": budget,
            "score_threshold": cutoff,
            "false_positives_per_radiograph": false_positives,
            "false_positive_boxes": round(false_positives * radiographs),
            "sensitivity": sensitivity if lesions else None,
            "matched_boxes": round(sensitivity * lesions),
        })
    return points


def _summarize_froc(data, replicates, seed):
    weights = _draw_weights(len(data.patients), replicates, seed)
    draws = {iou: _froc_draws(data, iou, weights) for iou in IOU_THRESHOLDS}
    output = {}
    for iou in IOU_THRESHOLDS:
        points = _froc_points(data, iou)
        primary = next(point for point in points if point["budget"] == PRIMARY_FP_BUDGET)
        output[iou] = {"operating_points": points, "primary_budget": {**primary, **_interval(draws[iou])}}

    strict = output[0.50]["primary_budget"]["sensitivity"]
    relaxed = output[0.25]["primary_budget"]["sensitivity"]
    return {
        "radiographs": int(data.image_counts.sum()),
        "reference_lesions": int(data.reference_counts.sum()),
        "iou_0_50": output[0.50],
        "iou_0_25": output[0.25],
        "iou_0_25_minus_0_50": {
            "estimate": relaxed - strict if strict is not None else None,
            **_interval(draws[0.25] - draws[0.50]),
        },
    }


def _froc_contrasts(data_by_scene, results, reference_scene, replicates, seed):
    all_patients = sorted({patient for data in data_by_scene.values() for patient in data.patients})
    indices = {patient: index for index, patient in enumerate(all_patients)}
    # Shared patient IDs receive identical weights even when they span scenarios.
    joint_weights = _draw_weights(len(all_patients), replicates, seed)
    draws = {
        scene: _froc_draws(data, 0.50, joint_weights[:, [indices[p] for p in data.patients]])
        for scene, data in data_by_scene.items()
    }
    estimates = {
        scene: result["froc"]["iou_0_50"]["primary_budget"]["sensitivity"]
        for scene, result in results.items()
    }
    reference = estimates[reference_scene]
    return {
        scene: {
            "estimate": estimate - reference if estimate is not None and reference is not None else None,
            **_interval(draws[scene] - draws[reference_scene]),
        }
        for scene, estimate in estimates.items() if scene != reference_scene
    }


def _site_classification(lesions):
    matched = [lesion for lesion in lesions if lesion["matched"]]
    correct = sum(lesion["gt_class"] == lesion["prediction_class"] for lesion in matched)
    return {
        "localized_lesions": len(matched),
        "correct_fracture_site": correct,
        "conditional_accuracy": correct / len(matched) if matched else None,
    }


def evaluate_cohort(images, thresholds=FROZEN_CLASS_THRESHOLDS, *, replicates=2000,
                    seed=20261124, reference_scene=None):
    """Evaluate one set of frozen outputs, grouped by scenario and patient."""
    if replicates < 1 or seed < 0:
        raise ValueError("replicates must be positive and seed must be non-negative")
    thresholds = validate_class_thresholds(thresholds)
    images_by_scene = {}
    seen = set()
    for image in images:
        scene = image["scene"]
        if not isinstance(scene, str) or not scene.strip():
            raise ValueError("each radiograph must declare a non-empty scene")
        image_id = image["image_id"]
        if not isinstance(image_id, str) or not image_id.strip() or image_id in seen:
            raise ValueError("each radiograph must have a unique non-empty image_id")
        seen.add(image_id)
        images_by_scene.setdefault(scene, []).append(image)
    if not images_by_scene:
        raise ValueError("at least one annotated radiograph is required")
    if reference_scene is not None and reference_scene not in images_by_scene:
        raise ValueError("reference_scene must be present in the input")

    results = {}
    froc_data = {}
    for index, (scene, rows) in enumerate(images_by_scene.items()):
        strict = fixed_threshold_patient_counts(rows, thresholds, 0.50)
        relaxed = fixed_threshold_patient_counts(rows, thresholds, 0.25)
        fixed = summarize_fixed_threshold_localization(strict, thresholds, 0.50)
        loose_count = sum(patient.localized for patient in relaxed.values())
        positives = fixed["reference_positive_patients"]
        fixed["localized_positive_patients_iou25"] = loose_count
        fixed["localization_sensitivity_iou25"] = loose_count / positives if positives else None
        tn = fixed["patient_confusion"]["tn"]
        fp = fixed["patient_confusion"]["fp"]
        fixed["specificity"] = tn / (tn + fp) if tn + fp else None
        fixed["confidence_intervals"] = _fixed_intervals(strict, relaxed, replicates, seed + index)
        froc_data[scene] = _froc_scene(rows, strict)
        lesion_states = analyze_lesion_states(rows, thresholds)
        results[scene] = {
            "fixed_threshold_localization": fixed,
            "froc": _summarize_froc(froc_data[scene], replicates, seed + index + 50),
            "fracture_site_classification": _site_classification(lesion_states["lesions"]),
            "five_lesion_outcomes": lesion_states["summary"]["all"],
        }

    return {
        "bootstrap": {"replicates": replicates, "seed": seed, "cluster": "patient_id",
                      "scene_order": list(results)},
        "primary_fp_budget": PRIMARY_FP_BUDGET,
        "scenes": results,
        "froc_contrasts": {
            "reference_scene": reference_scene,
            "iou_0_50_differences": _froc_contrasts(froc_data, results, reference_scene, replicates, seed + 500)
            if reference_scene is not None else {},
        },
    }
