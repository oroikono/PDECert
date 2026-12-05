import builtins
import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from experiments.collect_atlas_batch import (
    CollectionError,
    _case_payload,
    _validate_observed_model,
    extract_fields,
    generate,
    load_manifest,
    materialize,
    prompt_for,
)
from pdecert import Status, case_from_dict, load_record_bundle, verify


MANIFEST = Path("experiments/atlas_batches/qwen3_1_7b_batch01.json")


class AtlasBatchCollectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_manifest(MANIFEST)

    def test_predeclared_manifest_covers_eight_unique_cases(self):
        self.assertEqual(self.manifest["batch_version"], 1)
        self.assertEqual(len(self.manifest["cases"]), 8)
        identifiers = [case["id"] for case in self.manifest["cases"]]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        self.assertTrue(any(len(case["fields"]) == 2 for case in self.manifest["cases"]))

    def test_every_predeclared_problem_has_a_proved_reference_solution(self):
        references = {
            "qwen3-parametric-heat-01": {"u": "exp(-k*pi**2*t)*sin(pi*x)"},
            "qwen3-poisson-polynomial-01": {"u": "x*(1-x)+y*(1-y)"},
            "qwen3-wave-speed-two-01": {"u": "sin(pi*x)*cos(2*pi*t)"},
            "qwen3-burgers-shock-01": {"u": "1-tanh(5*(x-t))"},
            "qwen3-fisher-kpp-01": {"u": "(1+exp(x/sqrt(6)-5*t/6))**(-2)"},
            "qwen3-kdv-soliton-01": {"u": "2/cosh(x-4*t)**2"},
            "qwen3-transport-2d-01": {"u": "sin(pi*(x-t))*cos(pi*(y-2*t))"},
            "qwen3-coupled-wave-01": {
                "u": "sin(pi*x)*cos(pi*t)",
                "v": "cos(pi*x)*sin(pi*t)",
            },
        }

        for case in self.manifest["cases"]:
            loaded = case_from_dict(_case_payload(case, references[case["id"]]))
            report = verify(loaded.problem, loaded.candidate_fields, symbolic_timeout=5.0)
            self.assertEqual(report.status, Status.PROVED, case["id"])

    def test_extracts_single_and_coupled_final_fields(self):
        self.assertEqual(
            extract_fields("reasoning\nFINAL u: u(x,t) = sin(π*x)^2", ["u"]),
            {"u": "sin(pi*x)**2"},
        )
        self.assertEqual(
            extract_fields("FINAL u: sin(pi*x)\nFINAL v: cos(pi*x)", ["u", "v"]),
            {"u": "sin(pi*x)", "v": "cos(pi*x)"},
        )

    def test_rejects_missing_or_duplicate_final_fields(self):
        with self.assertRaisesRegex(CollectionError, "did not return field.*v"):
            extract_fields("FINAL u: x", ["u", "v"])
        with self.assertRaisesRegex(CollectionError, "more than once"):
            extract_fields("FINAL u: x\nFINAL u: y", ["u"])

    def test_offline_model_validation_requires_the_pinned_snapshot(self):
        revision = self.manifest["model"]["revision"]
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / revision
            snapshot.mkdir()
            download = Mock(return_value=str(snapshot))
            module = SimpleNamespace(HfApi=Mock(), snapshot_download=download)
            with patch.dict(sys.modules, {"huggingface_hub": module}):
                _validate_observed_model(self.manifest, local_files_only=True)

        download.assert_called_once_with(
            repo_id=self.manifest["model"]["identifier"],
            revision=revision,
            local_files_only=True,
        )

    def test_offline_model_validation_rejects_a_different_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / ("0" * 40)
            snapshot.mkdir()
            module = SimpleNamespace(
                HfApi=Mock(),
                snapshot_download=Mock(return_value=str(snapshot)),
            )
            with patch.dict(sys.modules, {"huggingface_hub": module}):
                with self.assertRaisesRegex(CollectionError, "model revision mismatch"):
                    _validate_observed_model(self.manifest, local_files_only=True)

    def _transcript(self, manifest, case, response):
        # Synthetic transport fixture; no model inference or natural output.
        return {
            "batch_id": manifest["id"],
            "case_id": case["id"],
            "generated_at": "2026-08-24T16:00:00+00:00",
            "generation": manifest["generation"],
            "model": manifest["model"],
            "prompt": prompt_for(case),
            "response": response,
            "transformers_version": "4.55.4",
        }

    def _without_model_setup(self, manifest, directory):
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "transformers", "huggingface_hub"}:
                raise AssertionError(f"resume preflight imported {name}")
            return original_import(name, *args, **kwargs)

        with (
            patch("builtins.__import__", side_effect=guarded_import),
            patch("experiments.collect_atlas_batch._validate_observed_model") as observed,
            redirect_stdout(io.StringIO()),
        ):
            generate(manifest, directory)
        observed.assert_not_called()

    def test_completed_resume_preserves_even_unparseable_attempts_without_model_setup(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"] = manifest["cases"][:3]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            saved = {}
            for index, (case, response) in enumerate(
                zip(manifest["cases"], ("", "  \n", "No FINAL expression."))
            ):
                transcript = self._transcript(manifest, case, response)
                if index == 1:
                    transcript["generated_at"] = "2026-08-24T16:00:00Z"
                transcript["transformers_version"] = "historical-runtime"
                path = root / f"{case['id']}.json"
                saved[path] = json.dumps(transcript, indent=3).encode() + b"\n"
                path.write_bytes(saved[path])
            self._without_model_setup(manifest, root)
            self.assertEqual({path: path.read_bytes() for path in root.iterdir()}, saved)
            report = materialize(
                manifest, root, root / "atlas", root / "report.json", root / "rejections"
            )
            self.assertEqual(
                [row["status"] for row in report["outcomes"]], ["not_materialized"] * 3
            )
            for path, content in saved.items():
                self.assertEqual((root / "rejections" / path.name).read_bytes(), content)
                self.assertEqual(path.read_bytes(), content)

    def test_completed_resume_cli_runs_with_retained_synthetic_transcript(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"] = manifest["cases"][:1]
        case = manifest["cases"][0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            run = root / "run"
            run.mkdir()
            path = run / f"{case['id']}.json"
            content = json.dumps(self._transcript(manifest, case, "")).encode()
            path.write_bytes(content)
            command = [
                sys.executable,
                "-m",
                "experiments.collect_atlas_batch",
                "generate",
                str(manifest_path),
                "--run-directory",
                str(run),
                "--local-files-only",
            ]
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(path.read_bytes(), content)
            conflicting = json.loads(content)
            conflicting["prompt"] = "another problem"
            path.write_text(json.dumps(conflicting))
            invalid = path.read_bytes()
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(str(path), result.stderr)
            self.assertIn("prompt does not match", result.stderr)
            self.assertEqual(path.read_bytes(), invalid)

    def test_resume_rejects_conflicting_or_incomplete_metadata_before_model_setup(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"] = manifest["cases"][:1]
        case = manifest["cases"][0]
        valid = self._transcript(manifest, case, "FINAL u: 0")
        changes = {
            "batch_id": "another-batch",
            "case_id": "another-case",
            "model": {**manifest["model"], "revision": "0" * 40},
            "generation": {**manifest["generation"], "max_new_tokens": 161},
            "prompt": "a different problem",
            "response": None,
            "generated_at": "not-a-timestamp",
            "transformers_version": "",
        }
        variants = [(name, {**valid, name: value}) for name, value in changes.items()]
        variants += [
            (f"missing {name}", {k: v for k, v in valid.items() if k != name}) for name in valid
        ]
        variants += [
            ("unknown field", {**valid, "unknown": "value"}),
            ("naive timestamp", {**valid, "generated_at": "2026-08-24T16:00:00"}),
            ("nontext timestamp", {**valid, "generated_at": 1}),
            ("nontext version", {**valid, "transformers_version": 1}),
            (
                "float token budget",
                {**valid, "generation": {**manifest["generation"], "max_new_tokens": 160.0}},
            ),
            (
                "integer sampling flag",
                {**valid, "generation": {**manifest["generation"], "do_sample": 0}},
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / f"{case['id']}.json"
            for name, transcript in variants:
                with self.subTest(name=name):
                    content = json.dumps(transcript).encode()
                    path.write_bytes(content)
                    with self.assertRaises(CollectionError):
                        self._without_model_setup(manifest, root)
                    self.assertEqual(path.read_bytes(), content)

    def test_resume_rejects_malformed_or_ambiguous_json_without_model_setup(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"] = manifest["cases"][:1]
        case = manifest["cases"][0]
        valid = json.dumps(self._transcript(manifest, case, "FINAL u: 0"))
        variants = [
            b"{",
            b"[]",
            b"\xff",
            (valid[:-1] + ', "batch_id": "another-batch"}').encode(),
            (valid[:-1] + ', "batch_id": ' + json.dumps(manifest["id"]) + "}").encode(),
            valid.replace('"max_new_tokens": 160', '"max_new_tokens": NaN').encode(),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / f"{case['id']}.json"
            for content in variants:
                with self.subTest(content=content):
                    path.write_bytes(content)
                    with self.assertRaises(CollectionError):
                        self._without_model_setup(manifest, root)
                    self.assertEqual(path.read_bytes(), content)

    def test_invalid_later_transcript_prevents_generating_an_earlier_missing_case(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"] = manifest["cases"][:2]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = manifest["cases"][1]
            content = json.dumps(self._transcript(manifest, case, "unparseable answer"))
            content = content.replace(manifest["id"], "another-batch")
            path = root / f"{case['id']}.json"
            path.write_text(content)
            with self.assertRaisesRegex(CollectionError, "identifier does not match"):
                self._without_model_setup(manifest, root)
            self.assertEqual(list(root.iterdir()), [path])
            self.assertEqual(path.read_text(), content)

    def test_partial_resume_only_generates_missing_cases_with_mock_model(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"] = manifest["cases"][:2]
        retained, missing = manifest["cases"]
        tokenizer = MagicMock(eos_token_id=7)
        tokenizer.apply_chat_template.return_value = "rendered prompt"
        tokenizer.return_value.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 4))}
        tokenizer.decode.return_value = "mock response without a valid candidate"
        model = Mock(device="cpu")
        model.generate.return_value = MagicMock()
        transformers = SimpleNamespace(
            __version__="mock-runtime",
            AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer)),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=Mock(return_value=model)),
        )
        torch = SimpleNamespace(inference_mode=Mock(return_value=nullcontext()))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / f"{retained['id']}.json"
            content = json.dumps(self._transcript(manifest, retained, "")).encode()
            path.write_bytes(content)
            with (
                patch.dict(sys.modules, {"torch": torch, "transformers": transformers}),
                patch("experiments.collect_atlas_batch._validate_observed_model") as observed,
                redirect_stdout(io.StringIO()),
            ):
                generate(manifest, root, local_files_only=True)
            observed.assert_called_once_with(manifest, local_files_only=True)
            self.assertEqual(path.read_bytes(), content)
            saved = json.loads((root / f"{missing['id']}.json").read_text())
            self.assertEqual(saved["case_id"], missing["id"])
            self.assertEqual(saved["prompt"], prompt_for(missing))
            self.assertEqual(saved["response"], tokenizer.decode.return_value)
            self.assertEqual(saved["transformers_version"], "mock-runtime")
            self.assertEqual(saved["generation"], manifest["generation"])
            self.assertEqual(saved["model"], manifest["model"])
            self.assertIsNotNone(datetime.fromisoformat(saved["generated_at"]).utcoffset())
        transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
            manifest["model"]["identifier"],
            revision=manifest["model"]["revision"],
            local_files_only=True,
        )
        transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
            manifest["model"]["identifier"],
            revision=manifest["model"]["revision"],
            local_files_only=True,
            torch_dtype="auto",
            device_map="auto",
        )
        model.generate.assert_called_once()
        self.assertEqual(
            model.generate.call_args.kwargs["max_new_tokens"],
            manifest["generation"]["max_new_tokens"],
        )

    def test_materializes_a_pending_bundle_without_changing_raw_output(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"] = manifest["cases"][:1]
        case = manifest["cases"][0]
        response = "analysis retained\nFINAL u: exp(-k*pi**2*t)*sin(pi*x)"
        transcript = self._transcript(manifest, case, response)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_directory = root / "run"
            run_directory.mkdir()
            (run_directory / f"{case['id']}.json").write_text(json.dumps(transcript))
            report = materialize(
                manifest,
                run_directory,
                root / "atlas",
                root / "report.json",
                root / "rejections",
            )
            record = load_record_bundle(root / "atlas" / "records" / case["id"])

        self.assertEqual(report["outcomes"][0]["status"], "materialized_pending_review")
        self.assertEqual(record["raw_output"], response)
        self.assertEqual(record["annotation"]["status"], "pending")
        self.assertIsNone(record["annotation"]["verdict"])
        self.assertEqual(record["origin"]["revision"], manifest["model"]["revision"])

    def test_parse_failure_is_reported_and_not_materialized(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"] = manifest["cases"][:1]
        case = manifest["cases"][0]
        transcript = self._transcript(manifest, case, "I cannot solve this problem.")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_directory = root / "run"
            run_directory.mkdir()
            transcript_bytes = json.dumps(transcript).encode()
            (run_directory / f"{case['id']}.json").write_bytes(transcript_bytes)
            report = materialize(
                manifest,
                run_directory,
                root / "atlas",
                root / "report.json",
                root / "rejections",
            )
            materialized = (root / "atlas" / "records" / case["id"]).exists()
            archived = root / "rejections" / f"{case['id']}.json"
            archived_bytes = archived.read_bytes()

        outcome = report["outcomes"][0]
        self.assertEqual(outcome["status"], "not_materialized")
        self.assertIn("did not return field", outcome["error"])
        self.assertEqual(archived_bytes, transcript_bytes)
        self.assertEqual(outcome["transcript"], str(archived))
        self.assertFalse(materialized)


if __name__ == "__main__":
    unittest.main()
