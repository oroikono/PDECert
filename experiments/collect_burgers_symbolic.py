"""Capture one bounded SymPy traveling-wave IVP attempt without filtering its result."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import mpmath
import sympy as sp
from sympy.core.function import AppliedUndef

from pdecert import (
    TemplateError,
    bind_symbolic_candidate,
    case_to_dict,
    load_record_bundle,
    template_from_dict,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = Path(__file__).with_name("burgers_symbolic_contract.json")


class CollectionError(ValueError):
    """A collection request or solver return cannot be admitted."""


def _write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def solver_inputs(contract):
    """Construct the exact supplied reduction; no candidate expression is provided."""
    z = sp.Symbol("z", real=True)
    field = sp.Function("U")(z)
    reduction = contract["reduction"]
    nu, speed, constant, initial = (
        sp.Rational(reduction[name])
        for name in ("viscosity", "speed", "integration_constant", "initial_value")
    )
    equation = sp.Eq(sp.diff(field, z), (field**2 / 2 - speed * field + constant) / nu)
    return z, field, equation, {field.subs(z, 0): initial}


def materialize_solution(contract, solution):
    """Only substitute the declared traveling coordinate into a live explicit RHS."""
    z, field, _, _ = solver_inputs(contract)
    if not isinstance(solution, sp.Equality) or solution.lhs != field:
        raise CollectionError("expected one explicit Eq(U(z), rhs)")
    rhs = solution.rhs
    if rhs.free_symbols - {z} or rhs.has(AppliedUndef, sp.Derivative, sp.Integral):
        raise CollectionError("unresolved constants, functions, derivatives or integrals")
    x, t = sp.symbols("x t", real=True)
    speed = sp.Rational(contract["reduction"]["speed"])
    expression = sp.sstr(rhs.subs(z, x - speed * t))
    try:
        return bind_symbolic_candidate(template_from_dict(contract["template"]), {"u": expression})
    except TemplateError as error:
        raise CollectionError(f"returned RHS is outside the restricted parser: {error}") from error


def _worker(directory: Path) -> None:
    contract = json.loads((directory / "contract.json").read_text(encoding="utf-8"))
    _, field, equation, initial = solver_inputs(contract)
    solver = contract["solver"]
    call = {
        "identifier": solver["identifier"],
        "equation": sp.sstr(equation),
        "function": sp.sstr(field),
        "ics": {sp.sstr(key): sp.sstr(value) for key, value in initial.items()},
        "hint": solver["hint"],
        "simplify": solver["simplify"],
    }
    _write_json(directory / "solver-input.json", call)
    try:
        solution = sp.dsolve(
            equation, field, hint=solver["hint"], ics=initial, simplify=solver["simplify"]
        )
    except (NotImplementedError, ValueError) as error:
        _write_json(
            directory / "outcome.json",
            {"status": "solver_error", "error_type": type(error).__name__, "reason": str(error)},
        )
        return

    generated_at = datetime.now(timezone.utc).isoformat()
    record = directory / contract["id"]
    record.mkdir()
    raw_output = sp.sstr(solution)
    (record / "raw-output.txt").write_bytes(raw_output.encode("utf-8"))
    try:
        case = materialize_solution(contract, solution)
    except CollectionError as error:
        _write_json(
            directory / "outcome.json",
            {"status": "unsupported", "reason": str(error), "generated_at": generated_at},
        )
        return

    _write_json(record / "case.json", case_to_dict(case))
    _write_json(
        record / "record.json",
        {
            "id": contract["id"],
            "origin": {
                "kind": "symbolic_solver",
                "producer": "SymPy with a supplied traveling-wave reduction",
                "identifier": solver["identifier"],
                "version": sp.__version__,
                "revision": None,
                "license": "BSD-3-Clause",
                "source_url": "https://docs.sympy.org/latest/modules/solvers/ode.html",
                "generated_at": generated_at,
                "input": json.dumps(
                    {
                        "call": call,
                        "coordinate_substitution": contract["reduction"]["coordinate"],
                        "contract_sha256": _sha256(directory / "contract.json"),
                    },
                    sort_keys=True,
                ),
            },
            "output_sha256": _sha256(record / "raw-output.txt"),
            "annotation": {
                "status": "pending",
                "verdict": None,
                "failure_modes": [],
                "rationale": None,
                "annotators": [],
            },
        },
    )
    _write_json(directory / "outcome.json", {"status": "materialized_pending_review"})


def collect(directory: Path, base_revision: str):
    """Reserve a fresh destination and retain one worker attempt, including failures."""
    if re.fullmatch(r"[0-9a-f]{40}", base_revision) is None:
        raise CollectionError("base_revision must be a full lowercase Git SHA")
    # Read the trusted contract before reserving output; it is not a candidate input.
    contract_bytes = CONTRACT.read_bytes()
    contract = json.loads(contract_bytes)
    template_from_dict(contract["template"])
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "contract.json").write_bytes(contract_bytes)
    started = {
        "collection_receipt_version": 1,
        "status": "started",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "base_revision": base_revision,
        "source_files_sha256": {
            path.relative_to(ROOT).as_posix(): _sha256(path)
            for path in (Path(__file__).resolve(), CONTRACT)
        },
        "environment": {
            "python_version": platform.python_version(),
            "sympy_version": sp.__version__,
            "mpmath_version": mpmath.__version__,
            "platform": sys.platform,
            "machine": platform.machine(),
        },
        "scope": contract["scope"],
        "problem_id": contract["problem_id"],
    }
    _write_json(directory / "started.json", started)
    command = [sys.executable, str(Path(__file__).resolve()), "_worker", str(directory.resolve())]
    try:
        process = subprocess.run(
            command, capture_output=True, timeout=contract["solver"]["timeout_seconds"], check=False
        )
    except subprocess.TimeoutExpired as error:
        stdout, stderr = error.stdout, error.stderr
        outcome = {
            "status": "timeout",
            "reason": "worker exceeded the declared wall-clock limit",
            "stdout_available": stdout is not None,
            "stderr_available": stderr is not None,
        }
    else:
        stdout, stderr = process.stdout, process.stderr
        if process.returncode:
            outcome = {"status": "worker_error", "returncode": process.returncode}
        else:
            outcome = json.loads((directory / "outcome.json").read_text(encoding="utf-8"))
    for name, content in (("worker-stdout.txt", stdout), ("worker-stderr.txt", stderr)):
        if content is not None:
            (directory / name).write_bytes(content)
    receipt = {
        **started,
        "status": outcome["status"],
        "outcome": outcome,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "files_sha256": {
            path.relative_to(directory).as_posix(): _sha256(path)
            for path in sorted(directory.rglob("*"))
            if path.is_file()
        },
    }
    _write_json(directory / "receipt.json", receipt)
    return receipt


def load_capture(directory: Path):
    """Check complete capture identity, not authorship or mathematical validity."""
    paths = {path.relative_to(directory).as_posix(): path for path in directory.rglob("*")}
    if any(path.is_symlink() for path in paths.values()):
        raise CollectionError("capture must not contain symlinks")
    receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
    if (
        not isinstance(receipt, dict)
        or type(receipt.get("collection_receipt_version")) is not int
        or receipt["collection_receipt_version"] != 1
        or receipt.get("status") != "materialized_pending_review"
    ):
        raise CollectionError("expected a version-one materialized capture")
    files = receipt.get("files_sha256")
    actual = {
        name: path for name, path in paths.items() if path.is_file() and name != "receipt.json"
    }
    if not isinstance(files, dict) or set(files) != set(actual):
        raise CollectionError("capture file inventory differs from receipt")
    for name, path in actual.items():
        if _sha256(path) != files[name]:
            raise CollectionError(f"capture digest mismatch: {name}")
    contract = json.loads((directory / "contract.json").read_text(encoding="utf-8"))
    record = load_record_bundle(directory / contract["id"])
    case = bind_symbolic_candidate(
        template_from_dict(contract["template"]), record["case"]["fields"]
    )
    if case_to_dict(case) != record["case"]:
        raise CollectionError("materialized case differs from the captured trusted template")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("collect")
    capture.add_argument("directory", type=Path)
    capture.add_argument("--base-revision", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("directory", type=Path)
    worker = commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    if arguments.command == "_worker":
        _worker(arguments.directory)
        return 0
    if arguments.command == "validate":
        load_capture(arguments.directory)
        print("Validated capture content identity; no mathematical replay or human label")
        return 0
    receipt = collect(arguments.directory, arguments.base_revision)
    print(receipt["status"])
    return 0 if receipt["status"] == "materialized_pending_review" else 2


if __name__ == "__main__":
    raise SystemExit(main())
