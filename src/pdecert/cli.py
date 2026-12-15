"""Command-line interface for PDECert."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from .atlas_evaluation import (
    AtlasEvaluationError,
    AtlasEvaluationOptions,
    evaluate_cross_artifact_atlas,
    load_atlas_evaluation,
    summarize_atlas_evaluation,
)
from .atlas_baselines import (
    AtlasBaselineError,
    FixedCollocationBaseline,
    DirectSympyBaseline,
    evaluate_atlas_baseline,
)
from .atlas_baseline_reports import atlas_baseline_report_sha256, load_atlas_baseline_report
from .atlas_comparison import AtlasComparisonError, compare_atlas_reports
from .corpus import CorpusError, load_atlas_coverage, load_corpus_source
from .core import Status, verify
from .manifests import (
    INTEGRITY_SCOPE,
    RUN_MANIFEST_VERSION,
    RunManifestError,
    run_manifest_sha256,
    validate_run_bundle,
)
from .quickstart import render_quickstart, run_quickstart
from .schema import SCHEMA_VERSION, SchemaError, load_case
from .templates import TEMPLATE_VERSION, TemplateError, load_template


EXIT_CODES = {
    Status.PROVED: 0,
    Status.REFUTED: 1,
    Status.INCONCLUSIVE: 2,
}
INPUT_ERROR = 64
SOFTWARE_ERROR = 70


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return parsed


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least one")
    return parsed


def _integer_at_least_two(value: str) -> int:
    parsed = int(value)
    if parsed < 2:
        raise argparse.ArgumentTypeError("must be at least two")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdecert",
        description="Evaluate PDE solution artifacts without treating sampling as proof.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    quickstart_parser = subcommands.add_parser(
        "quickstart",
        help="run the deterministic offline evidence demonstration",
    )
    quickstart_parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="print complete machine-readable reports and proposal provenance",
    )
    verify_parser = subcommands.add_parser("verify", help="verify one JSON case")
    verify_parser.add_argument("case", type=Path, help="path to a versioned JSON case")
    verify_parser.add_argument("-o", "--output", type=Path, help="write the JSON report to a file")
    verify_parser.add_argument(
        "--tolerance",
        type=_positive_float,
        default=1e-9,
        help="counterexample residual threshold (default: 1e-9)",
    )
    verify_parser.add_argument(
        "--samples-per-axis",
        type=_positive_integer,
        default=5,
        help="off-grid samples per variable (default: 5)",
    )
    verify_parser.add_argument(
        "--symbolic-timeout",
        type=_positive_float,
        default=2.0,
        help="seconds allowed for each symbolic check (default: 2)",
    )
    verify_parser.add_argument(
        "--max-expression-ops",
        type=_positive_integer,
        default=10_000,
        help="maximum input operations admitted to a symbolic check (default: 10000)",
    )

    corpus_parser = subcommands.add_parser("corpus", help="inspect versioned PDE candidate corpora")
    corpus_commands = corpus_parser.add_subparsers(dest="corpus_command", required=True)
    validate_parser = corpus_commands.add_parser(
        "validate", help="validate a corpus and summarize its coverage"
    )
    validate_parser.add_argument(
        "corpus",
        type=Path,
        help="path to a corpus JSON file or modular atlas directory",
    )
    evaluate_parser = corpus_commands.add_parser(
        "evaluate",
        help="evaluate selected symbolic and frozen-callable Atlas v2 records",
    )
    evaluate_parser.add_argument("corpus", type=Path, help="path to an Atlas v2 directory")
    evaluate_parser.add_argument(
        "--record",
        action="append",
        dest="record_ids",
        help="record ID to evaluate; repeat to select multiple records (default: all)",
    )
    evaluate_parser.add_argument("-o", "--output", type=Path, help="write the JSON report")
    evaluate_parser.add_argument(
        "--symbolic-tolerance",
        type=_positive_float,
        default=1e-9,
        help="symbolic counterexample threshold (default: 1e-9)",
    )
    evaluate_parser.add_argument(
        "--callable-tolerance",
        type=_positive_float,
        default=1e-6,
        help="callable counterexample threshold (default: 1e-6)",
    )
    evaluate_parser.add_argument(
        "--samples-per-axis",
        type=_integer_at_least_two,
        default=5,
        help="deterministic samples per coordinate axis (default: 5)",
    )
    evaluate_parser.add_argument(
        "--symbolic-timeout",
        type=_positive_float,
        default=2.0,
        help="seconds allowed for each symbolic check (default: 2)",
    )
    evaluate_parser.add_argument(
        "--max-expression-ops",
        type=_positive_integer,
        default=10_000,
        help="maximum input operations admitted to a symbolic check (default: 10000)",
    )
    summarize_parser = corpus_commands.add_parser(
        "summarize-evaluation",
        help="summarize a typed Atlas evaluation without aggregating evidence",
    )
    summarize_parser.add_argument(
        "evaluation",
        type=Path,
        help="path to a version-1 Atlas evaluation JSON file",
    )
    summarize_parser.add_argument("-o", "--output", type=Path, help="write the JSON summary")
    baseline_parser = corpus_commands.add_parser(
        "baseline",
        help="run a method-specific baseline over Atlas v2 records",
    )
    baseline_parser.add_argument("corpus", type=Path, help="path to an Atlas v2 directory")
    baseline_validate = corpus_commands.add_parser(
        "validate-baseline", help="check a saved baseline report without verifying its mathematics"
    )
    baseline_validate.add_argument(
        "report", type=Path, help="path to a baseline v1 or v2 JSON report"
    )
    comparison_parser = corpus_commands.add_parser(
        "compare-reports", help="compare saved method results without combining their evidence"
    )
    comparison_parser.add_argument(
        "evaluation", type=Path, help="path to an Atlas evaluation report"
    )
    comparison_parser.add_argument("baseline", type=Path, help="path to a baseline v1 or v2 report")
    comparison_parser.add_argument(
        "--atlas", type=Path, help="bind record identities and obligation scope to this Atlas v2"
    )
    comparison_parser.add_argument(
        "-o", "--output", type=Path, help="create a new JSON comparison file (never overwrite)"
    )
    baseline_parser.add_argument(
        "--method",
        choices=("fixed-collocation", "direct-sympy"),
        default="fixed-collocation",
        help="baseline adapter to run (default: fixed-collocation)",
    )
    baseline_parser.add_argument(
        "--record",
        action="append",
        dest="record_ids",
        help="record ID to evaluate; repeat to select multiple records (default: all)",
    )
    baseline_parser.add_argument("-o", "--output", type=Path, help="write the JSON report")
    baseline_parser.add_argument(
        "--decimal-precision",
        type=_positive_integer,
        default=None,
        help="mpmath decimal digits used for evaluation (default: 30; maximum: 100)",
    )
    baseline_parser.add_argument(
        "--points-per-axis",
        type=_integer_at_least_two,
        default=None,
        help="uniform samples per variable axis (default: 5)",
    )
    baseline_parser.add_argument(
        "--tolerance",
        type=_positive_float,
        default=None,
        help="absolute residual threshold (default: 1e-9)",
    )
    baseline_parser.add_argument(
        "--symbolic-timeout",
        type=_positive_float,
        default=None,
        help="direct-sympy deadline per binding/check (default: 2 seconds; range: 0.001–3600)",
    )
    baseline_parser.add_argument(
        "--max-expression-ops",
        type=_positive_integer,
        default=None,
        help="direct-sympy input operation budget per check (default: 10000)",
    )
    template_parser = subcommands.add_parser(
        "template", help="inspect candidate-free PDE problem templates"
    )
    template_commands = template_parser.add_subparsers(dest="template_command", required=True)
    template_validate = template_commands.add_parser(
        "validate", help="validate a versioned problem template"
    )
    template_validate.add_argument("template", type=Path, help="path to a template JSON file")
    run_parser = subcommands.add_parser("run", help="inspect digest-bound evaluation runs")
    run_commands = run_parser.add_subparsers(dest="run_command", required=True)
    run_validate = run_commands.add_parser(
        "validate", help="validate a run manifest and all referenced files"
    )
    run_validate.add_argument("manifest", type=Path, help="path to a run manifest JSON file")
    return parser


def _run_quickstart(arguments: argparse.Namespace) -> int:
    payload = run_quickstart()
    if arguments.json_output:
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(render_quickstart(payload), end="")
    return 0 if payload["passed"] else SOFTWARE_ERROR


def _run_verify(arguments: argparse.Namespace) -> int:
    try:
        case = load_case(arguments.case)
        report = verify(
            case.problem,
            case.candidate_fields,
            tolerance=arguments.tolerance,
            samples_per_axis=arguments.samples_per_axis,
            symbolic_timeout=arguments.symbolic_timeout,
            max_expression_ops=arguments.max_expression_ops,
        )
    except (OSError, SchemaError) as error:
        print(f"pdecert: {error}", file=sys.stderr)
        return INPUT_ERROR

    payload = {
        "problem": case.problem.name,
        "report": report.to_dict(),
        "schema_version": SCHEMA_VERSION,
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if arguments.output is None:
        print(rendered, end="")
    else:
        try:
            arguments.output.write_text(rendered)
        except OSError as error:
            print(f"pdecert: {error}", file=sys.stderr)
            return INPUT_ERROR
    return EXIT_CODES[report.status]


def _counts(values: Sequence[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _run_corpus_validate(arguments: argparse.Namespace) -> int:
    try:
        corpus = load_corpus_source(arguments.corpus)
    except (OSError, CorpusError) as error:
        print(f"pdecert: {error}", file=sys.stderr)
        return INPUT_ERROR

    records = corpus["records"]
    verdicts = [
        record["annotation"]["verdict"]
        for record in records
        if record["annotation"]["verdict"] is not None
    ]
    failure_modes = [mode for record in records for mode in record["annotation"]["failure_modes"]]
    summary = {
        "annotation_statuses": _counts([record["annotation"]["status"] for record in records]),
        "failure_modes": _counts(failure_modes),
        "name": corpus["name"],
        "origin_kinds": _counts([record["origin"]["kind"] for record in records]),
        "records": len(records),
        "verdicts": _counts(verdicts),
    }
    if "corpus_version" in corpus:
        summary["corpus_version"] = corpus["corpus_version"]
    else:
        summary.update(
            {
                "atlas_version": corpus["atlas_version"],
                "record_versions": _counts([str(record["record_version"]) for record in records]),
            }
        )
    coverage_path = arguments.corpus / "coverage.json"
    if arguments.corpus.is_dir() and coverage_path.exists():
        coverage = load_atlas_coverage(
            arguments.corpus,
            {record["id"] for record in records},
        )
        taxonomy = coverage["records"]
        summary.update(
            {
                "artifact_types": _counts(
                    [taxonomy[record["id"]]["artifact_type"] for record in records]
                ),
                "coverage_version": coverage["coverage_version"],
                "pde_families": _counts(
                    [
                        family
                        for record in records
                        for family in taxonomy[record["id"]]["pde_families"]
                    ]
                ),
                "spatial_dimensions": _counts(
                    [str(taxonomy[record["id"]]["spatial_dimension"]) for record in records]
                ),
            }
        )
    elif records and "artifact_type" in records[0]:
        summary["artifact_types"] = _counts([record["artifact_type"] for record in records])
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _require_new_output(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.lstat()
    except FileNotFoundError:
        return
    raise FileExistsError(f"output path already exists: {path}")


def _run_corpus_evaluate(arguments: argparse.Namespace) -> int:
    try:
        _require_new_output(arguments.output)
        payload = evaluate_cross_artifact_atlas(
            arguments.corpus,
            record_ids=arguments.record_ids,
            options=AtlasEvaluationOptions(
                symbolic_tolerance=arguments.symbolic_tolerance,
                callable_tolerance=arguments.callable_tolerance,
                samples_per_axis=arguments.samples_per_axis,
                symbolic_timeout=arguments.symbolic_timeout,
                max_expression_ops=arguments.max_expression_ops,
            ),
        )
    except (AtlasEvaluationError, OSError, ValueError) as error:
        print(f"pdecert: {error}", file=sys.stderr)
        return INPUT_ERROR

    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if arguments.output is None:
        print(rendered, end="")
    else:
        try:
            with arguments.output.open("x", encoding="utf-8") as destination:
                destination.write(rendered)
        except OSError as error:
            print(f"pdecert: {error}", file=sys.stderr)
            return INPUT_ERROR
    return 0


def _run_corpus_summarize_evaluation(arguments: argparse.Namespace) -> int:
    try:
        _require_new_output(arguments.output)
        payload = summarize_atlas_evaluation(load_atlas_evaluation(arguments.evaluation))
    except (AtlasEvaluationError, OSError, ValueError) as error:
        print(f"pdecert: {error}", file=sys.stderr)
        return INPUT_ERROR

    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if arguments.output is None:
        print(rendered, end="")
    else:
        try:
            with arguments.output.open("x", encoding="utf-8") as destination:
                destination.write(rendered)
        except OSError as error:
            print(f"pdecert: {error}", file=sys.stderr)
            return INPUT_ERROR
    return 0


def _run_corpus_baseline(arguments: argparse.Namespace) -> int:
    try:
        _require_new_output(arguments.output)
        if arguments.method == "direct-sympy":
            if any(
                value is not None
                for value in (
                    arguments.decimal_precision,
                    arguments.points_per_axis,
                    arguments.tolerance,
                )
            ):
                raise AtlasBaselineError("collocation options do not apply to direct-sympy")
            adapter = DirectSympyBaseline(
                symbolic_timeout=arguments.symbolic_timeout
                if arguments.symbolic_timeout is not None
                else 2.0,
                max_expression_ops=arguments.max_expression_ops
                if arguments.max_expression_ops is not None
                else 10_000,
            )
        else:
            if arguments.symbolic_timeout is not None or arguments.max_expression_ops is not None:
                raise AtlasBaselineError("symbolic options do not apply to fixed-collocation")
            adapter = FixedCollocationBaseline(
                decimal_precision=arguments.decimal_precision
                if arguments.decimal_precision is not None
                else 30,
                points_per_axis=arguments.points_per_axis
                if arguments.points_per_axis is not None
                else 5,
                tolerance=arguments.tolerance if arguments.tolerance is not None else 1e-9,
            )
        payload = evaluate_atlas_baseline(
            arguments.corpus, adapter, record_ids=arguments.record_ids
        )
    except (AtlasBaselineError, OSError, ValueError) as error:
        print(f"pdecert: {error}", file=sys.stderr)
        return INPUT_ERROR

    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if arguments.output is None:
        print(rendered, end="")
    else:
        try:
            with arguments.output.open("x", encoding="utf-8") as destination:
                destination.write(rendered)
        except OSError as error:
            print(f"pdecert: {error}", file=sys.stderr)
            return INPUT_ERROR
    return 0


def _run_corpus_validate_baseline(arguments: argparse.Namespace) -> int:
    try:
        report = load_atlas_baseline_report(arguments.report)
        summary = {
            "adapter": report["adapter"],
            "atlas": report["atlas"],
            "baseline_report_version": report["baseline_report_version"],
            "outcomes": _counts([record["outcome"] for record in report["records"]]),
            "records": len(report["records"]),
            "report_sha256": atlas_baseline_report_sha256(report),
            "validation_scope": "report_internal_consistency_only",
        }
    except (AtlasBaselineError, OSError, ValueError) as error:
        print(f"pdecert: {error}", file=sys.stderr)
        return INPUT_ERROR
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


def _run_corpus_compare_reports(arguments: argparse.Namespace) -> int:
    try:
        payload = compare_atlas_reports(
            load_atlas_evaluation(arguments.evaluation),
            load_atlas_baseline_report(arguments.baseline),
            atlas_path=arguments.atlas,
        )
        rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if arguments.output is None:
            print(rendered, end="")
        else:
            with arguments.output.open("x", encoding="utf-8") as destination:
                destination.write(rendered)
    except (
        AtlasComparisonError,
        AtlasEvaluationError,
        AtlasBaselineError,
        OSError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
        UnicodeError,
    ) as error:
        print(f"pdecert: {error}", file=sys.stderr)
        return INPUT_ERROR
    return 0


def _run_template_validate(arguments: argparse.Namespace) -> int:
    try:
        template = load_template(arguments.template)
    except (OSError, TemplateError) as error:
        print(f"pdecert: {error}", file=sys.stderr)
        return INPUT_ERROR
    summary = {
        "conditions": len(template.conditions),
        "field_names": list(template.field_names),
        "name": template.name,
        "parameters": {name: sorted(values) for name, values in template.parameters.items()},
        "pde_residuals": len(template.pde_residuals),
        "solution_semantics": template.solution_semantics,
        "template_version": TEMPLATE_VERSION,
        "variables": list(template.variables),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _run_manifest_validate(arguments: argparse.Namespace) -> int:
    try:
        manifest = validate_run_bundle(arguments.manifest)
    except (OSError, RunManifestError) as error:
        print(f"pdecert: {error}", file=sys.stderr)
        return INPUT_ERROR
    summary = {
        "artifact_id": manifest.candidate.artifact_id,
        "artifact_kind": manifest.candidate.kind,
        "evaluator": manifest.evaluator.name,
        "integrity_scope": INTEGRITY_SCOPE,
        "manifest_sha256": run_manifest_sha256(manifest),
        "manifest_version": RUN_MANIFEST_VERSION,
        "problem_id": manifest.problem_id,
        "run_id": manifest.run_id,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface and return a process exit code."""

    parser = _build_parser()
    arguments = parser.parse_args(argv)
    if arguments.command == "quickstart":
        return _run_quickstart(arguments)
    if arguments.command == "verify":
        return _run_verify(arguments)
    if arguments.command == "corpus" and arguments.corpus_command == "validate":
        return _run_corpus_validate(arguments)
    if arguments.command == "corpus" and arguments.corpus_command == "evaluate":
        return _run_corpus_evaluate(arguments)
    if arguments.command == "corpus" and arguments.corpus_command == "summarize-evaluation":
        return _run_corpus_summarize_evaluation(arguments)
    if arguments.command == "corpus" and arguments.corpus_command == "baseline":
        return _run_corpus_baseline(arguments)
    if arguments.command == "corpus" and arguments.corpus_command == "validate-baseline":
        return _run_corpus_validate_baseline(arguments)
    if arguments.command == "corpus" and arguments.corpus_command == "compare-reports":
        return _run_corpus_compare_reports(arguments)
    if arguments.command == "template" and arguments.template_command == "validate":
        return _run_template_validate(arguments)
    if arguments.command == "run" and arguments.run_command == "validate":
        return _run_manifest_validate(arguments)
    parser.error(f"unknown command: {arguments.command}")
    return INPUT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
