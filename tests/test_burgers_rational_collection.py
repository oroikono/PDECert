"""Synthetic plumbing tests; they never run an actual dsolve call."""

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sympy as sp

from experiments import collect_burgers_rational as rational
from experiments import collect_burgers_symbolic as legacy
from experiments import evaluate_burgers_rational as evaluation
from pdecert import Status, case_from_dict, verify


class RationalBurgersCollectionTests(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads(rational.CONTRACT.read_text())
        self.z, self.field, self.equation, self.initial = legacy.solver_inputs(self.contract)

    def mock_capture(self, directory, solution):
        def worker(command, **kwargs):
            self.assertEqual(Path(command[1]), Path(legacy.__file__).resolve())
            self.assertEqual(command[2], "_worker")
            self.assertEqual(kwargs["timeout"], 30)
            legacy._worker(Path(command[3]))
            return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

        with (
            patch("experiments.collect_burgers_rational.subprocess.run", side_effect=worker) as run,
            patch("experiments.collect_burgers_symbolic.sp.dsolve", return_value=solution) as solve,
        ):
            receipt = rational.collect(directory, "a" * 40)
        run.assert_called_once()
        solve.assert_called_once_with(
            self.equation, self.field, hint="1st_rational_riccati", ics=self.initial, simplify=True
        )
        return receipt

    def test_strategy_changes_only_solver_route_and_record_identity(self):
        old = json.loads(legacy.CONTRACT.read_text())
        for name in ("problem_id", "template", "reduction", "scope", "admission"):
            self.assertEqual(self.contract[name], old[name], name)
        self.assertNotEqual(self.contract["id"], old["id"])
        self.assertEqual(self.contract["strategy"], "rational-riccati-ivp-v1")
        self.assertEqual(self.contract["solver"]["hint"], "1st_rational_riccati")

    def test_retained_solver_record_and_source_identities_validate_without_reexecution(self):
        record = rational.load_capture(evaluation.CAPTURE)
        self.assertEqual(record["origin"]["kind"], "symbolic_solver")
        self.assertEqual(record["origin"]["version"], "1.14.0")
        self.assertIsNone(record["origin"]["revision"])
        self.assertEqual(record["annotation"]["status"], "pending")
        self.assertEqual(record["annotation"]["annotators"], [])
        self.assertEqual(
            record["output_sha256"], hashlib.sha256(record["raw_output"].encode()).hexdigest()
        )
        receipt = json.loads((evaluation.CAPTURE / "receipt.json").read_text())
        self.assertEqual(receipt["status"], "materialized_pending_review")
        self.assertEqual(receipt["strategy"], "rational-riccati-ivp-v1")
        self.assertEqual(
            json.loads(record["origin"]["input"])["call"]["hint"], "1st_rational_riccati"
        )

    def test_evaluation_rejects_a_different_problem_before_materializing_a_model(self):
        with (
            patch.object(
                evaluation.burgers_pinn_fixture, "validate_integrity_manifest", return_value={}
            ),
            patch.object(
                evaluation.burgers_pinn_fixture,
                "load_manifest",
                return_value={"problem_id": "different-task"},
            ),
            patch.object(evaluation.trained_burgers_pair, "build_case") as build,
        ):
            with self.assertRaisesRegex(ValueError, "problem identity"):
                evaluation.run()
        build.assert_not_called()

    def test_evaluation_refuses_an_existing_report_before_execution(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "report.json"
            report.write_bytes(b"preserve this report")
            with (
                patch.object(sys, "argv", ["evaluate", "--output", str(report)]),
                patch.object(evaluation, "run") as run,
            ):
                with self.assertRaises(FileExistsError):
                    evaluation.main()
            run.assert_not_called()
            self.assertEqual(report.read_bytes(), b"preserve this report")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "matched replay requires PyTorch")
    def test_real_frozen_pair_retains_separate_evidence_and_never_regenerates_the_solver(self):
        with patch(
            "experiments.collect_burgers_symbolic.sp.dsolve",
            side_effect=AssertionError("must not regenerate"),
        ):
            report = evaluation.run()
        self.assertEqual(report["capture"]["annotation_status"], "pending")
        lanes = {row["name"]: row["report"] for row in report["matched_report"]["lanes"]}
        self.assertEqual(set(lanes), {"sympy-rational", "trained-pinn"})
        self.assertIn(lanes["sympy-rational"]["status"], {"PROVED", "INCONCLUSIVE"})
        self.assertEqual(lanes["sympy-rational"]["exact_checks"]["Burgers PDE"], "identity")
        self.assertEqual(lanes["trained-pinn"]["status"], "REFUTED")
        self.assertEqual(lanes["trained-pinn"]["decision_evidence"], "EMPIRICAL")
        self.assertNotIn("status", report["matched_report"])
        self.assertNotIn("accuracy", report)

    def test_new_hint_is_called_once_and_wrong_explicit_field_stays_pending(self):
        solution = sp.Eq(self.field, 0)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "capture"
            receipt = self.mock_capture(directory, solution)
            self.assertEqual(receipt["status"], "materialized_pending_review")
            record = rational.load_capture(directory)
            self.assertEqual(record["raw_output"], sp.sstr(solution))
            self.assertEqual(record["annotation"]["status"], "pending")
            self.assertIsNone(record["annotation"]["verdict"])
            call = json.loads(record["origin"]["input"])["call"]
            self.assertEqual(call["hint"], "1st_rational_riccati")
            case = case_from_dict(record["case"])
            self.assertEqual(verify(case.problem, case.candidate_fields).status, Status.REFUTED)
            self.assertEqual(len(receipt["source_files_sha256"]), 4)

    def test_implicit_return_is_preserved_without_an_alternative_hint(self):
        solution = sp.Eq(self.field**2, self.z)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "capture"
            receipt = self.mock_capture(directory, solution)
            self.assertEqual(receipt["status"], "unsupported")
            bundle = directory / self.contract["id"]
            self.assertEqual((bundle / "raw-output.txt").read_bytes(), sp.sstr(solution).encode())
            self.assertFalse((bundle / "case.json").exists())
            with self.assertRaises(legacy.CollectionError):
                rational.load_capture(directory)

    def test_source_closure_and_copied_contract_are_checked_after_transport(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "capture"
            receipt = self.mock_capture(directory, sp.Eq(self.field, 0))
            altered = dict(receipt)
            altered["source_files_sha256"] = {"../outside": "0" * 64}
            (directory / "receipt.json").write_text(json.dumps(altered))
            with self.assertRaisesRegex(legacy.CollectionError, "source closure"):
                rational.load_capture(directory)
            contract = json.loads((directory / "contract.json").read_text())
            contract["strategy"] = "different-strategy"
            (directory / "contract.json").write_text(json.dumps(contract))
            receipt["files_sha256"]["contract.json"] = hashlib.sha256(
                (directory / "contract.json").read_bytes()
            ).hexdigest()
            (directory / "receipt.json").write_text(json.dumps(receipt))
            with self.assertRaisesRegex(legacy.CollectionError, "declared rational strategy"):
                rational.load_capture(directory)

    def test_receipt_headers_cannot_contradict_the_retained_strategy_or_outcome(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "capture"
            receipt = self.mock_capture(directory, sp.Eq(self.field, 0))
            for name, value in (
                ("strategy", "another-strategy"),
                ("problem_id", "another-problem"),
                ("outcome", {"status": "solver_error"}),
            ):
                with self.subTest(field=name):
                    changed = {**receipt, name: value}
                    (directory / "receipt.json").write_text(json.dumps(changed))
                    with self.assertRaisesRegex(legacy.CollectionError, "contradict"):
                        rational.load_capture(directory)

    def test_timeout_and_worker_error_preserve_observed_diagnostics(self):
        failures = [
            (
                subprocess.TimeoutExpired(["synthetic"], 30, output=b"partial", stderr=b"error"),
                "timeout",
            ),
            (SimpleNamespace(returncode=3, stdout=b"partial", stderr=b"error"), "worker_error"),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            for index, (result, expected) in enumerate(failures):
                with self.subTest(status=expected):
                    kwargs = (
                        {"side_effect": result}
                        if isinstance(result, Exception)
                        else {"return_value": result}
                    )
                    directory = Path(temporary) / str(index)
                    with patch(
                        "experiments.collect_burgers_rational.subprocess.run", **kwargs
                    ) as run:
                        receipt = rational.collect(directory, "a" * 40)
                    run.assert_called_once()
                    self.assertEqual(receipt["status"], expected)
                    self.assertEqual((directory / "worker-stdout.txt").read_bytes(), b"partial")
                    self.assertEqual((directory / "worker-stderr.txt").read_bytes(), b"error")

    def test_existing_path_bad_revision_and_changed_worker_stop_before_execution(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sentinel = root / "sentinel"
            sentinel.write_bytes(b"unchanged")
            with patch("experiments.collect_burgers_rational.subprocess.run") as run:
                with self.assertRaises(FileExistsError):
                    rational.collect(root, "a" * 40)
                with self.assertRaises(legacy.CollectionError):
                    rational.collect(root / "bad-revision", "main")
                with patch(
                    "experiments.collect_burgers_rational.legacy._sha256", return_value="0" * 64
                ):
                    with self.assertRaisesRegex(legacy.CollectionError, "worker differs"):
                        rational.collect(root / "changed-worker", "a" * 40)
            run.assert_not_called()
            self.assertEqual(list(root.iterdir()), [sentinel])
            self.assertEqual(sentinel.read_bytes(), b"unchanged")


if __name__ == "__main__":
    unittest.main()
