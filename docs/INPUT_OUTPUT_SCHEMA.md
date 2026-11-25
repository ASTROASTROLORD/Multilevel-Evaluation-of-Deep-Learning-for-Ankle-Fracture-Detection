# Input and output

Coordinates are `[x1, y1, x2, y2]` in the original image. Site labels are integers 0–3 in detector class order. Confidence scores range from 0 to 1.

## Patient analysis

See [the complete synthetic input](../examples/patient_input.json). Provide a `patient_id` and an `images` array. Each image has a unique `image_id`, detection records with `label`, `score`, and `box`, and reference records with `gt_id`, `label`, and `box`. Use an empty `ground_truth` array for a negative image. For analysis with reference annotations, declare references for every image.

The main results are `class_scores`, `class_predictions`, `fixed_threshold_localization`, `layer_2_lesion_localization` (same-class detection and FROC), `layer_3_post_localization_typing`, and `five_lesion_analysis` (post-matching outcomes). Without reference annotations, the interface supplies site scores and decisions. Patient and lesion sensitivities with zero reference denominators are JSON `null` in the fixed-threshold summary.

## Cohort analysis

Run `python -m interface.evaluate_cohort input.json output.json --reference-scene conventional`. Start from the [synthetic cohort input](../examples/cohort_input.json). Supply a flat `images` array and give each radiograph a unique `image_id`, a `scene`, and a `patient_id`. Use the same patient ID across the patient's radiographs and scenarios. Keep negative radiographs in the input with empty reference arrays, and use a unique `gt_id` for each reference box within a radiograph.

The aggregate JSON contains one result per scenario, with fixed-threshold recognition and localization, same-class FROC at IoU 0.50 and 0.25, conditional fracture-site classification, and five lesion outcomes. The optional `--reference-scene` adds jointly resampled FROC contrasts. Proportions and their differences are decimals, and undefined metrics are JSON `null`. An empty FROC operating point has a null score cutpoint and zero retained boxes.

The study intervals were verified with Python 3.10 and NumPy 1.26.4 using the default seed of 20261124 and 2,000 draws. The seed for each scenario depends on its order of first appearance in the input. The study order was conventional, pediatric, postoperative, then difficult. Pass each set of frozen predictions separately when checkpoints or analysis populations differ. See [patient-cluster confidence intervals](FOUR_LAYER_DIAGNOSTIC_FRAMEWORK.md#patient-cluster-confidence-intervals).

Machine-readable contracts are in [algorithm/schemas](../algorithm/schemas).
