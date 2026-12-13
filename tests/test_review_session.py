import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from experiments.review_corpus import (
    ReviewSessionError,
    load_or_create_review,
    main,
    new_review,
    progress_bar,
    render_record,
    run_session,
)
from pdecert import case_from_dict, load_corpus, load_corpus_source


def _one_record_corpus():
    corpus = copy.deepcopy(load_corpus("corpus/pilot.json"))
    corpus["records"] = corpus["records"][:1]
    return corpus


class ReviewSessionTests(unittest.TestCase):
    def test_card_contains_source_material_but_no_answer(self):
        corpus = _one_record_corpus()
        rendered = render_record(corpus["records"][0], 1, 1)
        self.assertIn("Candidate fields", rendered)
        self.assertIn("PDE residuals", rendered)
        self.assertIn("Unedited generator output", rendered)
        self.assertNotIn(corpus["records"][0]["origin"]["producer"], rendered)
        self.assertNotIn("PROVED", rendered)
        self.assertNotIn("provisional", rendered.lower())

    def test_existing_parametric_cards_show_coordinates_and_declared_assumptions(self):
        corpus = load_corpus_source("corpus/community")
        for identifier in ("qwen3-parametric-heat-01", "synthetic-heat-single-parameter"):
            record = next(record for record in corpus["records"] if record["id"] == identifier)
            before = copy.deepcopy(record)
            with self.subTest(identifier=identifier):
                rendered = render_record(record, 1, 1)
                self.assertIn("Variables: x, t, k\n", rendered)
                self.assertIn("Coordinates: x, t\n", rendered)
                self.assertIn('Parameters (declared assumptions): {"k": ["positive"]}\n', rendered)
                self.assertIn(record["raw_output"], rendered)
                self.assertEqual(record, before)

    def test_cards_distinguish_parameter_roles_and_assumptions_without_inference(self):
        # Synthetic presentation controls, not collected artifacts or human labels.
        record = _one_record_corpus()["records"][0]
        record["raw_output"] = "u(n) = sin(pi*n)"
        record["case"] = {
            "schema_version": 3,
            "name": "parameter scope display control",
            "variables": ["n"],
            "domains": {"n": [0, 1]},
            "parameters": {},
            "fields": {"u": "sin(pi*n)"},
            "pde_residuals": [{"name": "zero family", "expression": "u"}],
            "conditions": [],
        }
        cards = []
        for parameters in ({}, {"n": []}, {"n": ["integer"]}):
            record["case"]["parameters"] = parameters
            case_from_dict(record["case"])
            before = copy.deepcopy(record)
            rendered = render_record(record, 1, 1)
            cards.append(rendered)
            with self.subTest(parameters=parameters):
                coordinates = "(none)" if parameters else "n"
                self.assertIn(f"Coordinates: {coordinates}\n", rendered)
                self.assertIn(
                    f"Parameters (declared assumptions): {json.dumps(parameters)}\n", rendered
                )
                self.assertNotIn("positive", rendered)
                self.assertNotIn("nonzero", rendered)
                self.assertEqual(record, before)
        self.assertEqual(len(set(cards)), 3)

    def test_invalid_parameter_declaration_is_rejected_before_showing_a_card(self):
        corpus = _one_record_corpus()
        corpus["records"][0]["case"]["parameters"] = {"x": "positive"}
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "corpus.json", Path(directory) / "review.json"
            source.write_text(json.dumps(corpus))
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main([str(source), "--output", str(output)])
            self.assertEqual(code, 2)
            self.assertEqual(stdout.getvalue(), "")
            self.assertIn("parameters", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_valid_decision_is_saved_and_completes_session(self):
        corpus = _one_record_corpus()
        review = new_review(corpus)
        answers = iter(["v", "Direct substitution makes every represented residual zero."])
        messages = []
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "review.json"
            complete = run_session(
                corpus,
                review,
                output,
                input_fn=lambda prompt: next(answers),
                output_fn=messages.append,
            )
            resumed = load_or_create_review(output, corpus)
        self.assertTrue(complete)
        self.assertEqual(resumed["records"][0]["verdict"], "valid")
        self.assertEqual(resumed["records"][0]["failure_modes"], [])
        self.assertTrue(any("1/1" in message for message in messages))

    def test_invalid_decision_requires_and_saves_failure_modes(self):
        corpus = _one_record_corpus()
        review = new_review(corpus)
        answers = iter(["i", "7,4", "The PDE and initial trace are nonzero."])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "review.json"
            complete = run_session(
                corpus,
                review,
                output,
                input_fn=lambda prompt: next(answers),
                output_fn=lambda message: None,
            )
        self.assertTrue(complete)
        self.assertEqual(
            review["records"][0]["failure_modes"],
            ["pde_residual", "initial_condition"],
        )

    def test_quit_saves_resumable_blank_review(self):
        corpus = _one_record_corpus()
        review = new_review(corpus)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "review.json"
            complete = run_session(
                corpus,
                review,
                output,
                input_fn=lambda prompt: "q",
                output_fn=lambda message: None,
            )
            resumed = load_or_create_review(output, corpus)
        self.assertFalse(complete)
        self.assertIsNone(resumed["records"][0]["verdict"])

    def test_interruption_during_rationale_preserves_resumable_review(self):
        corpus = _one_record_corpus()
        review = new_review(corpus)

        def interrupted_input(prompt):
            if "Verdict" in prompt:
                return "v"
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "review.json"
            complete = run_session(
                corpus,
                review,
                output,
                input_fn=interrupted_input,
                output_fn=lambda message: None,
            )
            resumed = load_or_create_review(output, corpus)
        self.assertFalse(complete)
        self.assertIsNone(resumed["records"][0]["verdict"])

    def test_resume_refuses_different_corpus_order(self):
        corpus = copy.deepcopy(load_corpus("corpus/pilot.json"))
        review = new_review(corpus)
        review["records"].reverse()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "review.json"
            output.write_text(json.dumps(review))
            with self.assertRaisesRegex(ReviewSessionError, "do not match"):
                load_or_create_review(output, corpus)

    def test_progress_bar_reaches_full_width(self):
        self.assertEqual(progress_bar(20, 20), "[####################] 20/20")

    def test_main_accepts_a_modular_atlas_directory(self):
        corpus = load_corpus_source("corpus/community")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "review.json"
            messages = io.StringIO()
            with patch("sys.stdin", io.StringIO("q\n")), redirect_stdout(messages):
                exit_code = main(
                    [
                        "corpus/community",
                        "--output",
                        str(output),
                    ]
                )
            saved = json.loads(output.read_text())

        self.assertEqual(exit_code, 0)
        self.assertEqual(
            [record["id"] for record in saved["records"]],
            [record["id"] for record in corpus["records"]],
        )
        self.assertIn(f"CARD 1/{len(corpus['records'])}", messages.getvalue())


if __name__ == "__main__":
    unittest.main()
