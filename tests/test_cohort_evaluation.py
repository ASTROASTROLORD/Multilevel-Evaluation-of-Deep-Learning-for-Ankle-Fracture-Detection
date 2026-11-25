import json
from pathlib import Path
import unittest

from algorithm.diagnostic_analysis.cohort_evaluation import evaluate_cohort


class CohortEvaluationTests(unittest.TestCase):
    def test_synthetic_cohort_reports_the_three_manuscript_outputs(self):
        example = Path(__file__).resolve().parents[1] / "examples/cohort_input.json"
        images = json.loads(example.read_text(encoding="utf-8"))["images"]
        result = evaluate_cohort(images, replicates=64, reference_scene="conventional")

        pediatric = result["scenes"]["pediatric"]
        fixed = pediatric["fixed_threshold_localization"]
        self.assertEqual(fixed["patient_confusion"], {"tp": 1, "fn": 0, "tn": 1, "fp": 0})
        self.assertEqual(fixed["confidence_intervals"]["recognition_minus_localization"]["ci95"], [1, 1])
        self.assertEqual(pediatric["five_lesion_outcomes"]["counts"]["wrong_class"], 1)

        point = pediatric["froc"]["iou_0_50"]["primary_budget"]
        self.assertEqual(point["score_threshold"], 0.60)
        self.assertEqual(point["sensitivity"], 1)
        self.assertEqual(point["false_positives_per_radiograph"], 0.5)
        self.assertEqual(point["false_positive_boxes"], 1)

    def test_joint_bootstrap_applies_the_same_weights_to_shared_patients(self):
        box = [0, 0, 10, 10]
        images = [
            {"scene": scene, "image_id": f"{scene}-{patient}", "patient_id": patient,
             "ground_truth": [{"gt_id": 1, "label": 0, "box": box}],
             "detections": [{"label": 0, "score": 0.9, "box": box}] if patient == "matched" else []}
            for scene in ("conventional", "pediatric")
            for patient in ("matched", "missed")
        ]
        result = evaluate_cohort(images, replicates=64, reference_scene="conventional")
        contrast = result["froc_contrasts"]["iou_0_50_differences"]["pediatric"]
        self.assertEqual(contrast, {"estimate": 0, "ci95": [0, 0], "valid_replicates": 64})

    def test_no_reference_lesions_and_no_predictions_are_json_safe(self):
        negative = {"image_id": "negative", "patient_id": "p", "scene": "conventional",
                    "ground_truth": [], "detections": []}
        result = evaluate_cohort([negative], replicates=10)
        scene = result["scenes"]["conventional"]
        self.assertIsNone(scene["fixed_threshold_localization"]["recognition_sensitivity"])
        point = scene["froc"]["iou_0_50"]["primary_budget"]
        self.assertIsNone(point["sensitivity"])
        self.assertIsNone(point["score_threshold"])
        self.assertEqual(point["valid_replicates"], 0)
        json.dumps(result, allow_nan=False)

        positive = {**negative, "ground_truth": [{"gt_id": 1, "label": 0, "box": [0, 0, 10, 10]}]}
        point = evaluate_cohort([positive], replicates=10)["scenes"]["conventional"]["froc"]["iou_0_50"]["primary_budget"]
        self.assertEqual(point["sensitivity"], 0)
        self.assertEqual(point["ci95"], [0, 0])
