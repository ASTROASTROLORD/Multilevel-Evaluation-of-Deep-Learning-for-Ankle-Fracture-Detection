import math
import unittest

from algorithm.detector.detection_output import Detection
from algorithm.patient_level.layer_2_lesion_localization import (
    evaluate_fixed_threshold_localization,
    evaluate_lesion_detection,
)
from algorithm.diagnostic_analysis.category_specific_froc import (
    fp_at_sensitivity,
    match_detections,
    operating_curve,
    sensitivity_at_fp,
)


class FrocTests(unittest.TestCase):
    def test_fixed_threshold_comparison_uses_the_same_reference_positive_patients(self):
        box = [0, 0, 10, 10]
        reference = {"label": 0, "box": box}
        images = [
            {"patient_id": "p1", "image_id": "a", "ground_truth": [reference],
             "detections": [{"label": 0, "score": 0.62, "box": box}]},
            {"patient_id": "p1", "image_id": "b", "ground_truth": [],
             "detections": [{"label": 0, "score": 0.80, "box": box}]},
            {"patient_id": "p2", "image_id": "c", "ground_truth": [reference],
             "detections": [{"label": 1, "score": 0.90, "box": box},
                            {"label": 0, "score": 0.63, "box": box}]},
            {"patient_id": "p3", "image_id": "d", "ground_truth": [], "detections": []},
        ]
        result = evaluate_fixed_threshold_localization(images, [0.63, 0.76, 0.79, 0.68])
        self.assertEqual(result["patient_confusion"], {"tp": 2, "fn": 0, "tn": 1, "fp": 0})
        self.assertEqual(result["localized_positive_patients"], 1)
        self.assertEqual(result["recognized_without_localization"], 1)
        self.assertEqual(result["recognition_minus_localization"], 0.5)
        self.assertEqual(result["lesion_sensitivity"], 0.5)
        self.assertEqual(result["false_positives_per_radiograph"], 0.5)

    def test_level_two_pools_negative_images_and_groups_classes(self):
        images = [
            {"image_id": "positive", "ground_truth": [{"label": 0, "box": [0, 0, 10, 10]}],
             "detections": [{"label": 1, "score": 0.9, "box": [0, 0, 10, 10]},
                            {"label": 0, "score": 0.8, "box": [0, 0, 10, 10]}]},
            {"image_id": "negative", "ground_truth": [], "detections": []},
        ]
        result = evaluate_lesion_detection(images)
        self.assertEqual(result["detected_lesions"], 1)
        self.assertEqual(result["false_positive_boxes"], 1)
        self.assertEqual(result["sensitivity_at_fp_per_radiograph"]["0.25"], 0)
        self.assertEqual(result["sensitivity_at_fp_per_radiograph"]["0.5"], 1)

    def test_level_two_score_floor_top_100_and_empty_references(self):
        predictions = [{"label": 1, "score": 0.9, "box": [20, 20, 30, 30]}] * 100
        predictions.append({"label": 0, "score": 0.8, "box": [0, 0, 10, 10]})
        image = {"image_id": "i", "detections": predictions,
                 "ground_truth": [{"label": 0, "box": [0, 0, 10, 10]}]}
        result = evaluate_lesion_detection([image])
        self.assertEqual(result["detected_lesions"], 0)
        self.assertEqual(result["false_positive_boxes"], 100)
        image["detections"] = [{"label": 0, "score": 0.049, "box": [0, 0, 10, 10]}]
        self.assertEqual(evaluate_lesion_detection([image])["detected_lesions"], 0)
        image["detections"][0]["score"] = 0.05
        self.assertEqual(evaluate_lesion_detection([image])["detected_lesions"], 1)
        image["ground_truth"] = []
        result = evaluate_lesion_detection([image])
        self.assertIsNone(result["detection_sensitivity"])
        self.assertIsNone(result["sensitivity_at_fp_per_radiograph"]["1.0"])
        with self.assertRaises(ValueError):
            evaluate_lesion_detection([image, image])

    def test_score_ordered_one_to_one_matching(self):
        detections = [Detection("i", 0, 0.9, (0, 0, 10, 10)), Detection("i", 0, 0.8, (0, 0, 10, 10))]
        events = match_detections(detections, [{"box": [0, 0, 10, 10]}])
        self.assertEqual(events, [(0.9, 1, 0), (0.8, 0, 1)])

    def test_operating_point_has_no_extrapolation(self):
        curve = operating_curve([(0.9, 1, 0)], 2, 1)
        self.assertEqual(sensitivity_at_fp(curve, 0.0), 0.5)
        self.assertTrue(math.isnan(fp_at_sensitivity(curve, 0.8)))


if __name__ == "__main__":
    unittest.main()
