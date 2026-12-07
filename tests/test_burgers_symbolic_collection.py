"""Synthetic admission controls plus the separately retained real solver capture."""

import copy
import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sympy as sp

from experiments.collect_burgers_symbolic import (
    CONTRACT,
    CollectionError,
    _worker,
    collect,
    load_capture,
    materialize_solution,
    solver_inputs,
)
from pdecert import Status, case_from_dict, load_record_bundle, verify


class BurgersSymbolicCollectionTests(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads(CONTRACT.read_text())
        self.z, self.field, self.equation, self.initial = solver_inputs(self.contract)

    def test_predeclared_reduction_and_full_problem_scope(self):
        z, field = self.z, self.field
        expected = 5 * field**2 - 5 * field - sp.Rational(15, 4)
        self.assertEqual(self.equation, sp.Eq(sp.diff(field, z), expected))
        self.assertEqual(self.initial, {field.subs(z, 0): sp.Rational(1, 2)})
        self.assertEqual(
            self.contract["solver"],
            {
                "identifier": "sympy.dsolve",
                "hint": "separable",
                "simplify": True,
                "timeout_seconds": 30,
            },
        )
        template = self.contract["template"]
        self.assertEqual(template["solution_semantics"], "classical_strong")
        self.assertEqual(template["domains"], {"x": [-1.0, 1.0], "t": [0.0, 1.0]})
        self.assertEqual(len(template["pde_residuals"]), 1)
        self.assertEqual(len(template["conditions"]), 3)

    def test_retained_real_failure_has_complete_identity_without_fabricated_candidate(self):
        root = Path(__file__).resolve().parents[1]
        capture = root / "benchmarks/matched/burgers-classical-01/sympy"
        receipt = json.loads((capture / "receipt.json").read_text())
        self.assertEqual(receipt["status"], "solver_error")
        self.assertEqual(receipt["outcome"]["error_type"], "NotImplementedError")
        self.assertEqual(
            receipt["outcome"]["reason"],
            "Initial conditions produced too many solutions for constants",
        )
        self.assertEqual(json.loads((capture / "outcome.json").read_text()), receipt["outcome"])
        self.assertEqual((capture / "contract.json").read_bytes(), CONTRACT.read_bytes())
        actual = {path.name for path in capture.iterdir()} - {"receipt.json"}
        self.assertEqual(actual, set(receipt["files_sha256"]))
        for name, digest in receipt["files_sha256"].items():
            self.assertEqual(
                hashlib.sha256((capture / name).read_bytes()).hexdigest(), digest, name
            )
        for name, digest in receipt["source_files_sha256"].items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), digest, name)
        self.assertFalse((capture / self.contract["id"]).exists())
        with self.assertRaisesRegex(CollectionError, "materialized capture"):
            load_capture(capture)

    def test_synthetic_exact_control_uses_only_coordinate_substitution(self):
        # Hand-declared equation-fidelity control, not the collected artifact.
        rhs = sp.Rational(1, 2) - sp.tanh(5 * self.z)
        case = materialize_solution(self.contract, sp.Eq(self.field, rhs))
        x, t = case.problem.variables
        self.assertEqual(case.candidate_fields, {"u": rhs.subs(self.z, x - t / 2)})
        report = verify(case.problem, case.candidate_fields, symbolic_timeout=2)
        self.assertEqual(report.status, Status.PROVED)

    def test_wrong_explicit_candidate_is_retained_without_success_filter(self):
        solution = sp.Eq(self.field, 0)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "contract.json").write_bytes(CONTRACT.read_bytes())
            with patch(
                "experiments.collect_burgers_symbolic.sp.dsolve", return_value=solution
            ) as solve:
                _worker(root)
            solve.assert_called_once_with(
                self.equation, self.field, hint="separable", ics=self.initial, simplify=True
            )
            record = load_record_bundle(root / self.contract["id"])
            case = case_from_dict(record["case"])
            report = verify(case.problem, case.candidate_fields, symbolic_timeout=2)
            self.assertEqual(report.status, Status.REFUTED)
            self.assertEqual(
                (root / self.contract["id"] / "raw-output.txt").read_bytes(),
                sp.sstr(solution).encode(),
            )
            self.assertEqual(record["annotation"]["status"], "pending")
            self.assertIsNone(record["annotation"]["verdict"])
            self.assertEqual(record["origin"]["revision"], None)
            self.assertEqual(
                json.loads(record["origin"]["input"])["call"]["equation"], sp.sstr(self.equation)
            )

    def test_unsupported_returns_are_preserved_without_a_substitute_field(self):
        z, field = self.z, self.field
        solutions = [
            [sp.Eq(field, z)],
            sp.Eq(field**2, z),
            sp.Eq(field, z + sp.Symbol("C1")),
            sp.Eq(field, sp.Function("F")(z)),
            sp.Eq(field, sp.Integral(z, z)),
            sp.Eq(field, sp.gamma(z)),
        ]
        for solution in solutions:
            with self.subTest(solution=solution), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / "contract.json").write_bytes(CONTRACT.read_bytes())
                with patch(
                    "experiments.collect_burgers_symbolic.sp.dsolve", return_value=solution
                ) as solve:
                    _worker(root)
                solve.assert_called_once()
                self.assertEqual(
                    (root / self.contract["id"] / "raw-output.txt").read_bytes(),
                    sp.sstr(solution).encode(),
                )
                self.assertEqual(
                    json.loads((root / "outcome.json").read_text())["status"], "unsupported"
                )
                self.assertFalse((root / self.contract["id"] / "case.json").exists())

    def test_solver_error_is_recorded_without_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "contract.json").write_bytes(CONTRACT.read_bytes())
            with patch(
                "experiments.collect_burgers_symbolic.sp.dsolve",
                side_effect=NotImplementedError("unsupported IVP"),
            ) as solve:
                _worker(root)
            solve.assert_called_once()
            self.assertEqual(
                json.loads((root / "outcome.json").read_text())["status"], "solver_error"
            )
            self.assertFalse((root / self.contract["id"]).exists())

    def test_existing_destination_is_rejected_before_worker_setup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "sentinel").write_bytes(b"preserve")
            with patch("experiments.collect_burgers_symbolic.subprocess.run") as run:
                with self.assertRaises(FileExistsError):
                    collect(root, "a" * 40)
            run.assert_not_called()
            self.assertEqual((root / "sentinel").read_bytes(), b"preserve")
            with self.assertRaisesRegex(CollectionError, "full lowercase Git SHA"):
                collect(root / "missing", "main")
            self.assertFalse((root / "missing").exists())

    def test_timeout_and_worker_failure_remain_failed_captures(self):
        outcomes = [
            (
                subprocess.TimeoutExpired(
                    ["synthetic worker"], 30, output=b"partial stdout", stderr=b"partial stderr"
                ),
                "timeout",
            ),
            (
                SimpleNamespace(returncode=3, stdout=b"", stderr=b"synthetic failure"),
                "worker_error",
            ),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            for index, (result, status) in enumerate(outcomes):
                root = Path(temporary) / str(index)
                kwargs = (
                    {"side_effect": result}
                    if isinstance(result, Exception)
                    else {"return_value": result}
                )
                with patch("experiments.collect_burgers_symbolic.subprocess.run", **kwargs) as run:
                    receipt = collect(root, "a" * 40)
                run.assert_called_once()
                self.assertEqual(run.call_args.kwargs["timeout"], 30)
                self.assertEqual(receipt["status"], status)
                with self.assertRaisesRegex(CollectionError, "materialized capture"):
                    load_capture(root)
                self.assertTrue((root / "started.json").is_file())
                self.assertTrue((root / "receipt.json").is_file())
                if status == "timeout":
                    self.assertTrue(receipt["outcome"]["stdout_available"])
                    self.assertTrue(receipt["outcome"]["stderr_available"])
                    self.assertEqual((root / "worker-stdout.txt").read_bytes(), b"partial stdout")
                    self.assertEqual((root / "worker-stderr.txt").read_bytes(), b"partial stderr")

    def test_capture_integrity_rejects_tampering_and_changed_task(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture = root / "capture"

            def synthetic_worker(*args, **kwargs):
                with patch(
                    "experiments.collect_burgers_symbolic.sp.dsolve",
                    return_value=sp.Eq(self.field, 0),
                ):
                    _worker(capture)
                return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

            with patch(
                "experiments.collect_burgers_symbolic.subprocess.run", side_effect=synthetic_worker
            ):
                receipt = collect(capture, "a" * 40)
            self.assertEqual(load_capture(capture)["annotation"]["status"], "pending")
            for index, name in enumerate(receipt["files_sha256"]):
                with self.subTest(file=name):
                    changed = root / str(index)
                    shutil.copytree(capture, changed)
                    path = changed / name
                    path.write_bytes(path.read_bytes() + b" ")
                    with self.assertRaisesRegex(CollectionError, "digest mismatch"):
                        load_capture(changed)

            changed = root / "changed-task"
            shutil.copytree(capture, changed)
            case_path = changed / self.contract["id"] / "case.json"
            payload = json.loads(case_path.read_text())
            payload["domains"]["x"][1] = 2.0
            case_path.write_text(json.dumps(payload))
            rebound = copy.deepcopy(receipt)
            name = case_path.relative_to(changed).as_posix()
            rebound["files_sha256"][name] = hashlib.sha256(case_path.read_bytes()).hexdigest()
            (changed / "receipt.json").write_text(json.dumps(rebound))
            with self.assertRaisesRegex(CollectionError, "trusted template"):
                load_capture(changed)

            for name in ("extra-file", "../outside"):
                with self.subTest(unbound=name):
                    rebound = copy.deepcopy(receipt)
                    rebound["files_sha256"][name] = "0" * 64
                    (capture / "receipt.json").write_text(json.dumps(rebound))
                    with self.assertRaisesRegex(CollectionError, "file inventory"):
                        load_capture(capture)

            (capture / "receipt.json").write_text(json.dumps(receipt))
            (capture / "external-link").symlink_to(CONTRACT)
            with self.assertRaisesRegex(CollectionError, "symlinks"):
                load_capture(capture)


if __name__ == "__main__":
    unittest.main()
