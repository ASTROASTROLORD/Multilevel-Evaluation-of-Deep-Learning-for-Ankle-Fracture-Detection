# Multilevel Evaluation

The study asks whether recognition of a fracture-positive patient is accompanied by a correctly localized fracture, and how these outcomes vary across clinical scenarios. A patient-level decision uses the maximum score across views, so it can register a positive result even when no prediction meets the reference-box matching criterion.

The four levels were applied retrospectively to the same retained predictions. A fixed-threshold comparison measures recognition and matched localization on a common patient denominator. A common false-positive budget supports comparison of lesion detection across scenarios. Class-agnostic spatial matching allows classification errors to be counted among localized lesions, and retaining those matches allows lesion outcomes to distinguish localization, site assignment, and score threshold attainment.

## Level 1. Patient-level recognition

For each patient, take the highest retained score for each fracture site across all radiographs. A site without a prediction receives a score of zero. The patient is classified as positive if any site score meets its frozen threshold. A reference-positive patient has at least one target fracture on an included radiograph.

Choose thresholds on conventional validation patients by maximizing each site's F1 over 0.05–0.95 in steps of 0.01. For equal F1, choose the threshold closest to 0.50, then the higher threshold. In detector class order, the frozen thresholds are 0.63 for lateral malleolus, 0.76 for medial malleolus, 0.79 for posterior malleolus, and 0.68 for distal tibia. For AUROC and AUPRC, use the maximum raw score across sites and views as the continuous patient score.

## Level 2. Lesion detection

On each radiograph, process predictions in descending score order. For each prediction, choose the available same-class reference box with the highest IoU and match it if IoU is at least 0.50. A fracture visible on two views contributes one reference box per radiograph.

For FROC, sweep retained scores and pool detection events within each scenario. Report the highest observed lesion sensitivity within each of 0.125, 0.25, 0.5, 1, and 2 false positives per radiograph, without interpolation. The denominator for lesion sensitivity is all reference lesions. All radiographs, including reference negatives, contribute to the false-positive rate per radiograph. Each scenario can have a different score cutpoint at the same false-positive budget.

Repeat same-class FROC at IoU 0.25 to evaluate the effect of the overlap criterion. For class-agnostic FROC, pool all site classes before matching on each radiograph.

## Level 3. Fracture-site classification

Start from the retained predictions and match each radiograph independently, without a class constraint. Process predictions in descending score order and assign each to the highest-IoU available reference box at IoU ≥0.50. For equal prediction scores, use detector class order and then input order. Calculate the proportion of spatial matches assigned to the correct fracture site.

## Level 4. Post-matching threshold assessment

Keep the Level 3 assignments. The class and frozen score thresholds are assessed on the matched predictions. Every reference lesion falls into one of the following categories.

| Outcome | Rule |
| --- | --- |
| No candidate at IoU ≥0.25 | No retained prediction overlaps the reference at IoU ≥0.25. |
| Insufficient localization or matching | A candidate overlaps at IoU ≥0.25, but the reference remains unmatched at IoU ≥0.50. |
| Wrong site class | The spatial match predicts another site. |
| Correct class below threshold | The spatial match predicts the right site and falls below its frozen threshold. |
| Correct class meeting threshold | The spatial match predicts the right site and meets its frozen threshold. |

Report each outcome as a proportion of all reference lesions.

## Paired recognition and localization at frozen thresholds

For the exploratory paired comparison in Table 4, apply the frozen class thresholds to the predictions before one-to-one, same-class matching at IoU ≥0.50. A patient with at least one qualifying match counts as localized. The denominator for both recognition and localization is the same set of reference-positive patient–scenario records. The difference is the proportion classified as positive without a qualifying same-class match. Repeat the localization comparison at IoU ≥0.25.

## Patient-cluster confidence intervals

Use 2,000 percentile bootstrap draws by default. For recognition, localization, their paired difference, and fixed-threshold lesion sensitivity, resample the reference-positive patients within each scenario. The same draws are used for recognition and localization. False positives per radiograph and the FROC sensitivity estimates use all patient groups, retaining every radiograph of each sampled patient. Use Wilson intervals for specificity and for recognition when all or none of the positive patients are recognized.

For FROC, evaluate the distinct retained scores within each resample and assign both IoU analyses the same patient weights. Report intervals at the primary budget of one false positive per radiograph. For between-scenario FROC contrasts, resample the union of patient groups and apply the same weight to a patient appearing in multiple scenarios.

The [cohort evaluation command](INPUT_OUTPUT_SCHEMA.md#cohort-analysis) reports these results with the matching and outcome counts.

## Detector inputs

The study uses a [four-class Faster R-CNN with a ResNet-50-FPN backbone](../algorithm/detector/faster_rcnn_r50_fpn.py). It resizes radiographs with aspect ratio preserved to an 800-pixel short side and a 1,333-pixel long-side limit, uses RGB ImageNet normalization, and pads the right and bottom to multiples of 32. Provide boxes in original-image coordinates after class-wise NMS at IoU 0.50, with scores ≥0.05 and at most 100 boxes per radiograph across all classes.
