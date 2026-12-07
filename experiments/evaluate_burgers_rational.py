"""Evaluate the retained solver field and frozen PINN with separate native evidence."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import mpmath
import sympy as sp

from experiments import burgers_pinn_fixture, collect_burgers_rational, trained_burgers_pair
from pdecert import (
    EvaluationLane,
    LaneVerificationOptions,
    MatchedCase,
    SymbolicCandidate,
    __version__ as pdecert_version,
    case_from_dict,
    verify_matched_case,
)


ROOT = Path(__file__).resolve().parents[1]
CAPTURE = ROOT / "benchmarks/matched/burgers-classical-01/sympy-rational"
FIXTURE = ROOT / trained_burgers_pair.DEFAULT_FIXTURE
INTEGRITY = ROOT / trained_burgers_pair.DEFAULT_INTEGRITY


def run(capture: Path = CAPTURE):
    """Reevaluate fixed artifacts; do not regenerate a candidate or alter labels."""
    started_at = datetime.now(timezone.utc).isoformat()
    record = collect_burgers_rational.load_capture(capture)
    receipt = json.loads((capture / "receipt.json").read_text())
    integrity = burgers_pinn_fixture.validate_integrity_manifest(
        FIXTURE, INTEGRITY, repository_root=ROOT
    )
    manifest = burgers_pinn_fixture.load_manifest(FIXTURE)
    if manifest["problem_id"] != receipt["problem_id"]:
        raise ValueError("frozen PINN problem identity differs from the captured symbolic task")
    symbolic = case_from_dict(record["case"])
    original, _ = trained_burgers_pair.build_case(FIXTURE)
    trained = next(lane for lane in original.lanes if lane.name == "trained-pinn")
    pair = MatchedCase(
        receipt["problem_id"],
        original.coordinate_names,
        original.field_names,
        original.solution_semantics,
        (
            EvaluationLane(
                "sympy-rational",
                symbolic.problem,
                SymbolicCandidate.from_expressions(symbolic.candidate_fields),
            ),
            trained,
        ),
    )
    report = verify_matched_case(
        pair,
        options={
            "sympy-rational": LaneVerificationOptions(
                tolerance=1e-9, samples_per_axis=7, symbolic_timeout=2, max_expression_ops=10000
            ),
            "trained-pinn": LaneVerificationOptions(tolerance=1e-3, samples_per_axis=7),
        },
    )
    import torch

    sources = [
        *sorted((ROOT / "src/pdecert").glob("*.py")),
        Path(__file__).resolve(),
        Path(trained_burgers_pair.__file__).resolve(),
        Path(burgers_pinn_fixture.__file__).resolve(),
        Path(collect_burgers_rational.__file__).resolve(),
    ]
    return {
        "suite": "burgers-rational-pair-v1",
        "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Classical strong Burgers PDE plus initial and both boundary traces on [-1,1] x [0,1].",
        "evidence_note": "Native per-artifact evidence only; no aggregate verdict, independent label or solution-error guarantee. Generator and symbolic verifier share SymPy.",
        "capture": {
            "receipt_sha256": burgers_pinn_fixture.file_sha256(capture / "receipt.json"),
            "case_sha256": burgers_pinn_fixture.file_sha256(capture / record["id"] / "case.json"),
            "raw_output_sha256": record["output_sha256"],
            "annotation_status": record["annotation"]["status"],
        },
        "fixture": {
            "artifact_id": manifest["artifact_id"],
            "problem_id": manifest["problem_id"],
            "artifact_sha256": integrity["artifact_sha256"],
            "configuration_sha256": integrity["configuration_sha256"],
            "weights_sha256": manifest["weights_sha256"],
            "training_source_files_sha256": integrity["source_files_sha256"],
            "recorded_training": manifest["training"],
        },
        "configuration": {
            "symbolic": {
                "tolerance": 1e-9,
                "samples_per_axis": 7,
                "symbolic_timeout_seconds": 2,
                "max_expression_ops": 10000,
            },
            "callable": {
                "tolerance": 1e-3,
                "samples_per_axis": 7,
                "dtype": "float64",
                "device": "cpu",
            },
        },
        "environment": {
            "python_version": platform.python_version(),
            "pdecert_version": pdecert_version,
            "sympy_version": sp.__version__,
            "mpmath_version": mpmath.__version__,
            "torch_version": torch.__version__,
            "platform": sys.platform,
            "machine": platform.machine(),
        },
        "evaluator_sources_sha256": {
            path.relative_to(ROOT).as_posix(): burgers_pinn_fixture.file_sha256(path)
            for path in sources
        },
        "matched_report": report.to_dict(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=CAPTURE)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    with arguments.output.open("x", encoding="utf-8") as stream:
        json.dump(run(arguments.capture), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(f"Wrote separate Burgers lane evidence to {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
