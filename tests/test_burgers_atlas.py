"""Recorded Burgers intake: transport checks and explicitly empirical replay."""

import builtins
import hashlib
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pdecert import (
    AtlasEvaluationOptions,
    CorpusError,
    EvidenceLevel,
    Status,
    bind_symbolic_candidate,
    compare_atlas_reports,
    evaluate_atlas_baseline,
    evaluate_cross_artifact_atlas,
    load_cross_artifact_atlas,
    load_template,
    validate_frozen_callable_integrity,
    verify,
)
from pdecert.atlas_baselines import DirectSympyBaseline, FixedCollocationBaseline


ROOT = Path(__file__).resolve().parents[1]
ATLAS = ROOT / "corpus" / "burgers"
RECORD_ID = "trained-burgers-pinn-01"
BUNDLE = ATLAS / "records" / RECORD_ID
LEGACY = ROOT / "benchmarks" / "matched" / "burgers-classical-01"


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _refresh_digest(bundle, name):
    metadata = json.loads((bundle / "record.json").read_text())
    entry = metadata["files"][name]
    entry["sha256"] = hashlib.sha256((bundle / entry["path"]).read_bytes()).hexdigest()
    _write_json(bundle / "record.json", metadata)


class BurgersAtlasTests(unittest.TestCase):
    def test_record_preserves_identity_recorded_origin_and_pending_annotation(self):
        atlas = load_cross_artifact_atlas(ATLAS)
        self.assertEqual([row["id"] for row in atlas["records"]], [RECORD_ID])
        record = atlas["records"][0]
        original = json.loads((LEGACY / "pinn.json").read_text())
        self.assertEqual(record["problem_id"], "burgers-traveling-wave-classical-01")
        self.assertEqual(record["artifact_type"], "callable_model")
        self.assertEqual(record["artifact"], original)
        self.assertEqual(record["origin"]["kind"], "trained_model")
        self.assertEqual(record["origin"]["identifier"], original["artifact_id"])
        self.assertEqual(record["origin"]["generated_at"], original["training"]["generated_at"])
        recorded_input = json.loads(record["origin"]["input"])
        for name, value in recorded_input["training_configuration"].items():
            self.assertEqual(value, original["training"][name])
        self.assertEqual(record["annotation"]["status"], "pending")
        self.assertIsNone(record["annotation"]["verdict"])
        self.assertEqual(record["annotation"]["annotators"], [])

    def test_artifact_copy_and_derived_receipt_retain_legacy_content(self):
        self.assertEqual(
            (BUNDLE / "artifact.json").read_bytes(), (LEGACY / "pinn.json").read_bytes()
        )
        legacy = json.loads((LEGACY / "integrity.json").read_text())
        derived = validate_frozen_callable_integrity(
            BUNDLE / "artifact.json", BUNDLE / "integrity.json", repository_root=ROOT
        )
        self.assertEqual(derived["schema_version"], 2)
        self.assertEqual(
            derived["training_run"], {"executor": "euler", "run_id": legacy["euler_job_id"]}
        )
        for name in ("base_revision", "artifact_sha256", "configuration_sha256", "weights_sha256"):
            self.assertEqual(derived[name], legacy[name])
        self.assertEqual(
            derived["source_files_sha256"],
            {
                **legacy["source_files_sha256"],
                (LEGACY / "integrity.json").relative_to(ROOT).as_posix(): hashlib.sha256(
                    (LEGACY / "integrity.json").read_bytes()
                ).hexdigest(),
            },
        )

    def test_core_loading_and_symbolic_baseline_abstention_do_not_import_torch(self):
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("Burgers transport validation must not import PyTorch")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=guarded_import):
            load_cross_artifact_atlas(ATLAS)
            for adapter in (FixedCollocationBaseline(), DirectSympyBaseline()):
                (row,) = evaluate_atlas_baseline(ATLAS, adapter)["records"]
                self.assertEqual(row["outcome"], "unsupported")
                self.assertTrue(row["reason"])

    def test_template_reproduces_the_declared_analytical_control(self):
        # A synthetic equation-fidelity control, not a new natural symbolic record.
        template = load_template(BUNDLE / "template.json")
        case = bind_symbolic_candidate(template, {"u": "1/2 - tanh(5*(x-t/2))"})
        report = verify(case.problem, case.candidate_fields, symbolic_timeout=2.0)
        self.assertEqual(report.status, Status.PROVED)
        self.assertEqual(report.decision_evidence, EvidenceLevel.EXACT)
        self.assertEqual(len(template.pde_residuals), 1)
        self.assertEqual(len(template.conditions), 3)

    def test_tampered_artifact_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "atlas"
            shutil.copytree(ATLAS, copied)
            artifact = copied / "records" / RECORD_ID / "artifact.json"
            artifact.write_bytes(artifact.read_bytes() + b" ")
            with self.assertRaisesRegex(CorpusError, "does not match artifact.json"):
                load_cross_artifact_atlas(copied)

    def test_changed_weights_fail_even_with_updated_outer_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "atlas"
            shutil.copytree(ATLAS, copied)
            bundle = copied / "records" / RECORD_ID
            artifact = json.loads((bundle / "artifact.json").read_text())
            artifact["state_dict"]["0.bias"][0] += 0.125
            _write_json(bundle / "artifact.json", artifact)
            _refresh_digest(bundle, "artifact")
            with self.assertRaisesRegex(CorpusError, "weights_sha256"):
                load_cross_artifact_atlas(copied)

    def test_reordered_template_coordinates_are_incompatible(self):
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "atlas"
            shutil.copytree(ATLAS, copied)
            bundle = copied / "records" / RECORD_ID
            template = json.loads((bundle / "template.json").read_text())
            template["variables"].reverse()
            _write_json(bundle / "template.json", template)
            _refresh_digest(bundle, "problem")
            with self.assertRaisesRegex(CorpusError, "must match template variables in order"):
                load_cross_artifact_atlas(copied)

    def test_unsupported_weak_solution_semantics_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / "atlas"
            shutil.copytree(ATLAS, copied)
            bundle = copied / "records" / RECORD_ID
            template = json.loads((bundle / "template.json").read_text())
            template["solution_semantics"] = "weak"
            _write_json(bundle / "template.json", template)
            _refresh_digest(bundle, "problem")
            with self.assertRaisesRegex(CorpusError, "solution_semantics"):
                load_cross_artifact_atlas(copied)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Burgers replay requires PyTorch")
    def test_atlas_replays_the_frozen_empirical_witness_and_binds_saved_comparisons(self):
        evaluation = evaluate_cross_artifact_atlas(
            ATLAS,
            options=AtlasEvaluationOptions(callable_tolerance=1e-3, samples_per_axis=7),
        )
        (row,) = evaluation["records"]
        report = row["report"]
        self.assertEqual(report["status"], "REFUTED")
        self.assertEqual(report["decision_evidence"], "EMPIRICAL")
        historical = json.loads((ROOT / "results" / "trained-burgers-pair.json").read_text())
        historical_lane = next(
            lane for lane in historical["matched_report"]["lanes"] if lane["name"] == "trained-pinn"
        )
        witness = report["witness"]
        expected = historical_lane["report"]["witness"]
        self.assertEqual(witness["constraint"], expected["constraint"])
        for coordinate in ("x", "t"):
            self.assertAlmostEqual(
                witness["point"][coordinate], expected["point"][coordinate], delta=1e-12
            )
        self.assertAlmostEqual(witness["residual"], expected["residual"], delta=1e-10)
        for adapter in (FixedCollocationBaseline(), DirectSympyBaseline()):
            baseline = evaluate_atlas_baseline(ATLAS, adapter)
            compared = compare_atlas_reports(evaluation, baseline, atlas_path=ATLAS)
            self.assertEqual(compared["records"][0]["pdecert"]["report"], report)
            self.assertEqual(compared["records"][0]["baseline"]["outcome"], "unsupported")
            self.assertNotIn("status", compared)


if __name__ == "__main__":
    unittest.main()
