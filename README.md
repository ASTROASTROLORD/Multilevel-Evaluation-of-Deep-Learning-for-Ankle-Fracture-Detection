# Multicenter, Multilevel Evaluation of Deep Learning for Ankle Fracture Detection across Clinical Scenarios

This repository implements the study's multilevel evaluation of ankle fracture detection in conventional, pediatric, postoperative, and difficult-case scenarios.

## Multilevel evaluation

The evaluation asks whether patient-level recognition is accompanied by correct lesion localization across clinical scenarios. We retrospectively assessed patient-level recognition, lesion detection, and fracture-site classification using retained predictions from the same detector. Post-matching threshold assessment uses the fracture-site classification matches to assign each reference lesion one of five outcomes.

![Figure 1. Training and evaluation, four-level diagnostic evaluation, and five mutually exclusive lesion outcomes](docs/study-workflow.png)

See the [evaluation methods](docs/FOUR_LAYER_DIAGNOSTIC_FRAMEWORK.md) for the matching rules and the exploratory paired comparison of recognition and localization.

## Usage

### Setup

From the repository root, create a virtual environment with Python 3.10 or later and install the package. The installation includes NumPy.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The cohort analysis runs on saved detection boxes and reference annotations. The public examples use synthetic data. Access to study radiographs and annotations is governed by institutional approvals, and the study-trained checkpoint is not distributed. The [Faster R-CNN configuration](algorithm/detector/faster_rcnn_r50_fpn.py) records the detector settings used with MMDetection 3.3.0.

### How to use

1. **Prepare your cohort.** For each radiograph, provide retained detections with boxes, site labels, and scores, along with reference boxes, a patient ID, and a clinical scenario label. Include radiographs without target fractures and give them empty reference arrays. Use the [synthetic input template](examples/cohort_input.json) and the [input specification](docs/INPUT_OUTPUT_SCHEMA.md#cohort-analysis).

2. **Run the multilevel evaluation.** Pass your cohort JSON and an output path. To try the method with synthetic data, substitute `examples/cohort_input.json` for your input file.

   ```bash
   python -m interface.evaluate_cohort cohort_input.json cohort_output.json
   ```

   The output summarizes patient-level recognition and matched localization, lesion detection, fracture-site classification, and the five reference-lesion outcomes by scenario. Add `--reference-scene conventional` to compare lesion detection across scenarios, replacing `conventional` with your reference scenario label. The command uses the study's frozen class thresholds and 2,000 patient-cluster bootstrap draws by default. To use your own thresholds, pass four scores with `--threshold` in detector class order.

Run the [synthetic tests](tests) with `python -m unittest discover -s tests`.

## Citation

[Citation](CITATION.cff) · [MIT license](LICENSE)
