"""Layer 2: same-class lesion detection and pooled image-level FROC."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from algorithm.detector.detection_output import CLASS_NAMES, parse_detections
from algorithm.diagnostic_analysis.category_specific_froc import (
    match_detections, operating_curve, sensitivity_at_fp,
)
from algorithm.diagnostic_analysis.five_lesion_states import (
    SCORE_FLOOR, MAX_PREDICTIONS_PER_IMAGE,
)
from .threshold_policy import validate_class_thresholds


def match_annotated_images(images, iou_threshold, thresholds=None):
    """Yield each image, its reference count, and its same-class match events."""
    image_ids = set()
    for image in images:
        image_id = image["image_id"]
        if not isinstance(image_id, str) or not image_id.strip() or image_id in image_ids:
            raise ValueError("each image must have a unique non-empty image_id")
        image_ids.add(image_id)
        predictions = parse_detections(image_id, {
            "bboxes": [item["box"] for item in image["detections"]],
            "scores": [item["score"] for item in image["detections"]],
            "labels": [item["label"] for item in image["detections"]],
        })
        predictions = sorted(predictions, key=lambda item: -item.score)
        predictions = [item for item in predictions[:MAX_PREDICTIONS_PER_IMAGE]
                       if item.score >= SCORE_FLOOR]
        if thresholds is not None:
            predictions = [item for item in predictions if item.score >= thresholds[item.label]]
        references = parse_detections(image_id, {
            "bboxes": [item["box"] for item in image["ground_truth"]],
            "scores": [1.0] * len(image["ground_truth"]),
            "labels": [item["label"] for item in image["ground_truth"]],
        })
        events = []
        for label in range(len(CLASS_NAMES)):
            events.extend(match_detections(
                [item for item in predictions if item.label == label],
                [{"box": item.box} for item in references if item.label == label],
                iou_threshold,
            ))
        yield image, len(references), events
    if not image_ids:
        raise ValueError("at least one image is required")


def evaluate_lesion_detection(images, iou_threshold: float = 0.50) -> dict:
    """Pool per-image, same-class matches across the supplied patient or cohort.

    Detections must have undergone class-wise NMS. Include negative images in
    the cohort to measure false positives per radiograph.
    """
    events = []
    reference_count = image_count = 0
    for _, references, image_events in match_annotated_images(images, iou_threshold):
        image_count += 1
        reference_count += references
        events.extend(image_events)
    curve = operating_curve(events, reference_count, image_count)
    detected = sum(event[1] for event in events)
    sensitivity = detected / reference_count if reference_count else None
    return {
        "iou_threshold": iou_threshold,
        "matching": "per-image, same-class, descending-score, one-to-one",
        "score_floor": SCORE_FLOOR,
        "max_predictions_per_image": MAX_PREDICTIONS_PER_IMAGE,
        "images": image_count,
        "reference_lesions": reference_count,
        "detected_lesions": detected,
        "false_positive_boxes": sum(event[2] for event in events),
        "detection_sensitivity": sensitivity,
        # Compatibility fields now follow the same-class Level 2 definition.
        "localized_lesions": detected,
        "localization_sensitivity": sensitivity,
        "froc_curve": [
            {"threshold": score, "sensitivity": recall if reference_count else None,
             "fp_per_radiograph": fp}
            for score, recall, fp in curve
        ],
        "sensitivity_at_fp_per_radiograph": {
            str(budget): sensitivity_at_fp(curve, budget) if reference_count else None
            for budget in (0.125, 0.25, 0.5, 1.0, 2.0)
        },
    }


@dataclass
class PatientLocalizationCounts:
    images: int = 0
    reference_lesions: int = 0
    detected_lesions: int = 0
    false_positive_boxes: int = 0
    recognized: bool = False
    localized: bool = False


def fixed_threshold_patient_counts(images, thresholds, iou_threshold):
    """Accumulate fixed-threshold contributions for patient-cluster resampling."""
    thresholds = validate_class_thresholds(thresholds)
    recognizes_without_boxes = 0.0 in thresholds
    patients = {}
    for image, references, events in match_annotated_images(images, iou_threshold, thresholds):
        patient_id = image["patient_id"]
        if not isinstance(patient_id, str) or not patient_id.strip():
            raise ValueError("each image must have a non-empty patient_id")
        if patient_id not in patients:
            patients[patient_id] = PatientLocalizationCounts(recognized=recognizes_without_boxes)
        patient = patients[patient_id]
        matches = sum(event[1] for event in events)
        patient.images += 1
        patient.reference_lesions += references
        patient.detected_lesions += matches
        patient.false_positive_boxes += sum(event[2] for event in events)
        patient.recognized |= bool(events)
        patient.localized |= bool(matches)
    return patients


def summarize_fixed_threshold_localization(patients, thresholds, iou_threshold):
    """Summarize fixed-threshold patient and lesion outcomes in one scenario."""
    counts = patients.values()
    image_count = sum(row.images for row in counts)
    reference_count = sum(row.reference_lesions for row in counts)
    matched_count = sum(row.detected_lesions for row in counts)
    false_positives = sum(row.false_positive_boxes for row in counts)
    confusion = Counter((bool(row.reference_lesions), row.recognized) for row in counts)
    tp = confusion[True, True]
    fn = confusion[True, False]
    tn = confusion[False, False]
    fp = confusion[False, True]
    positive_count = tp + fn
    localized_count = sum(row.localized for row in counts)
    return {
        "iou_threshold": iou_threshold,
        "class_thresholds": dict(zip(CLASS_NAMES, thresholds)),
        "patients": len(patients),
        "images": image_count,
        "reference_positive_patients": positive_count,
        "recognized_positive_patients": tp,
        "localized_positive_patients": localized_count,
        "recognized_without_localization": tp - localized_count,
        "patient_confusion": {"tp": tp, "fn": fn, "tn": tn, "fp": fp},
        "recognition_sensitivity": tp / positive_count if positive_count else None,
        "localization_sensitivity": localized_count / positive_count if positive_count else None,
        "recognition_minus_localization": (tp - localized_count) / positive_count if positive_count else None,
        "reference_lesions": reference_count,
        "detected_lesions": matched_count,
        "lesion_sensitivity": matched_count / reference_count if reference_count else None,
        "false_positive_boxes": false_positives,
        "false_positives_per_radiograph": false_positives / image_count,
    }


def evaluate_fixed_threshold_localization(images, thresholds, iou_threshold: float = 0.50) -> dict:
    """Compare recognition and matched localization in one cohort (paper Table 4).

    Supply annotated images with a patient_id, including negative images.
    Predictions pass their class threshold before same-class matching. Both
    patient sensitivities use the same reference-positive patient denominator.
    """
    thresholds = validate_class_thresholds(thresholds)
    patients = fixed_threshold_patient_counts(images, thresholds, iou_threshold)
    return summarize_fixed_threshold_localization(patients, thresholds, iou_threshold)


def summarize_localization(record, ground_truth_by_class: dict[int, list[dict]], iou_threshold: float = 0.5) -> dict:
    if len(record.image_ids) != 1:
        raise ValueError("multiple images require evaluate_lesion_detection with per-image references")
    matched = Counter()
    false_positive = Counter()
    retained = sorted(record.detections, key=lambda item: -item.score)[:MAX_PREDICTIONS_PER_IMAGE]
    for label in range(len(CLASS_NAMES)):
        predictions = [item for item in retained if item.label == label and item.score >= SCORE_FLOOR]
        events = match_detections(predictions, ground_truth_by_class.get(label, []), iou_threshold)
        matched[label] += sum(event[1] for event in events)
        false_positive[label] += sum(event[2] for event in events)
    return {
        "iou_threshold": iou_threshold,
        "true_positives": {CLASS_NAMES[key]: value for key, value in matched.items()},
        "false_positives": {CLASS_NAMES[key]: value for key, value in false_positive.items()},
    }
