"""Atlas CLI output preservation; mocked payloads are transport controls only."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from pdecert import evaluate_cross_artifact_atlas, summarize_atlas_evaluation
from pdecert.cli import INPUT_ERROR, main


class AtlasCLIOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluation = evaluate_cross_artifact_atlas(
            "corpus/matched", record_ids=["qwen3-fisher-kpp-01"]
        )
        cls.summary = summarize_atlas_evaluation(cls.evaluation)
        cls.baselines = [
            json.loads(Path(f"tests/fixtures/atlas-baseline-v{version}.json").read_text())
            for version in (1, 2)
        ]

    def scenarios(self, root):
        source = root / "evaluation.json"
        source.write_text(json.dumps(self.evaluation))
        return [
            (
                ["corpus", "evaluate", "corpus/matched"],
                "evaluate_cross_artifact_atlas",
                self.evaluation,
                self.evaluation,
            ),
            (
                ["corpus", "baseline", "corpus/matched"],
                "evaluate_atlas_baseline",
                self.baselines[0],
                self.baselines[0],
            ),
            (
                ["corpus", "baseline", "corpus/matched", "--method", "direct-sympy"],
                "evaluate_atlas_baseline",
                self.baselines[1],
                self.baselines[1],
            ),
            (
                ["corpus", "summarize-evaluation", str(source)],
                "load_atlas_evaluation",
                self.evaluation,
                self.summary,
            ),
        ]

    def run_cli(self, arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_stdout_and_fresh_files_preserve_complete_native_payloads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, (arguments, producer, value, expected) in enumerate(self.scenarios(root)):
                with self.subTest(command=arguments):
                    with patch(f"pdecert.cli.{producer}", return_value=value):
                        code, stdout, stderr = self.run_cli(arguments)
                        destination = root / f"report-{index}.json"
                        saved = self.run_cli([*arguments, "--output", str(destination)])
                    self.assertEqual((code, stderr), (0, ""))
                    self.assertEqual(saved, (0, "", ""))
                    self.assertEqual(json.loads(stdout), expected)
                    self.assertEqual(destination.read_text(), stdout)

    def test_existing_destinations_are_rejected_before_producing_or_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing = root / "existing.json"
            existing.write_bytes(b"preserve this evidence")
            folder = root / "existing-directory"
            folder.mkdir()
            link = root / "existing-link"
            link.symlink_to(existing)
            missing = root / "absent-target"
            dangling = root / "dangling-link"
            dangling.symlink_to(missing)
            hardlink = root / "hard-link"
            hardlink.hardlink_to(existing)
            for arguments, producer, _, _ in self.scenarios(root):
                for destination in (existing, folder, link, dangling, hardlink):
                    with self.subTest(command=arguments, destination=destination.name):
                        with patch(f"pdecert.cli.{producer}") as execute:
                            code, stdout, stderr = self.run_cli(
                                [*arguments, "--output", str(destination)]
                            )
                        self.assertEqual((code, stdout), (INPUT_ERROR, ""))
                        self.assertIn("output path already exists", stderr)
                        execute.assert_not_called()
                        self.assertEqual(existing.read_bytes(), b"preserve this evidence")
                        self.assertTrue(folder.is_dir())
                        self.assertTrue(link.is_symlink())
                        self.assertTrue(dangling.is_symlink())
                        self.assertFalse(missing.exists())

    def test_late_files_and_symlinks_cannot_replace_exclusive_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, (arguments, producer, value, _) in enumerate(self.scenarios(root)):
                for kind in ("file", "symlink"):
                    destination = root / f"late-{index}-{kind}"
                    missing = root / f"absent-{index}"

                    def arrive(*args, **kwargs):
                        if kind == "file":
                            destination.write_bytes(b"arrived after preflight")
                        else:
                            destination.symlink_to(missing)
                        return value

                    with self.subTest(command=arguments, kind=kind):
                        with patch(f"pdecert.cli.{producer}", side_effect=arrive) as execute:
                            code, stdout, stderr = self.run_cli(
                                [*arguments, "--output", str(destination)]
                            )
                        execute.assert_called_once()
                        self.assertEqual((code, stdout), (INPUT_ERROR, ""))
                        self.assertTrue(stderr)
                        if kind == "file":
                            self.assertEqual(destination.read_bytes(), b"arrived after preflight")
                        else:
                            self.assertTrue(destination.is_symlink())
                            self.assertFalse(missing.exists())

    def test_invalid_or_unsupported_inputs_do_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invalid = root / "invalid.json"
            invalid.write_bytes(b"{")
            commands = [
                ["corpus", "evaluate", "corpus/community"],
                ["corpus", "baseline", "corpus/community"],
                ["corpus", "baseline", "corpus/community", "--method", "direct-sympy"],
                ["corpus", "summarize-evaluation", str(invalid)],
            ]
            for index, arguments in enumerate(commands):
                destination = root / f"invalid-output-{index}.json"
                with self.subTest(command=arguments):
                    code, stdout, stderr = self.run_cli([*arguments, "--output", str(destination)])
                    self.assertEqual((code, stdout), (INPUT_ERROR, ""))
                    self.assertTrue(stderr)
                    self.assertFalse(destination.exists())
                    self.assertEqual(invalid.read_bytes(), b"{")

    def test_summary_output_cannot_overwrite_its_input(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "evaluation.json"
            original = json.dumps(self.evaluation).encode()
            source.write_bytes(original)
            code, stdout, stderr = self.run_cli(
                ["corpus", "summarize-evaluation", str(source), "--output", str(source)]
            )
            self.assertEqual((code, stdout), (INPUT_ERROR, ""))
            self.assertTrue(stderr)
            self.assertEqual(source.read_bytes(), original)

    def test_unexpected_preflight_io_errors_stop_before_the_producer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for arguments, producer, _, _ in self.scenarios(root):
                with self.subTest(command=arguments):
                    with (
                        patch.object(Path, "lstat", side_effect=PermissionError("denied")),
                        patch(f"pdecert.cli.{producer}") as execute,
                    ):
                        code, stdout, stderr = self.run_cli(
                            [*arguments, "--output", str(root / "new.json")]
                        )
                    self.assertEqual((code, stdout), (INPUT_ERROR, ""))
                    self.assertIn("denied", stderr)
                    execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
