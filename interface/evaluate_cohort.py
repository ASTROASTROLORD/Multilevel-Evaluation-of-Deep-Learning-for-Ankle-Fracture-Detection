"""Evaluate frozen predictions across clinical scenarios."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from algorithm.diagnostic_analysis.cohort_evaluation import evaluate_cohort
from algorithm.diagnostic_analysis.five_lesion_states import FROZEN_CLASS_THRESHOLDS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON with an images array")
    parser.add_argument("output", type=Path, help="Destination for the aggregate JSON")
    parser.add_argument("--threshold", type=float, nargs=4, default=FROZEN_CLASS_THRESHOLDS)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--reference-scene", help="Scenario for joint FROC contrasts")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    result = evaluate_cohort(payload["images"], args.threshold, replicates=args.replicates,
                             seed=args.seed, reference_scene=args.reference_scene)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
