"""One declared rational-Riccati experiment using the unchanged capture worker."""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from experiments import collect_burgers_symbolic as legacy
from pdecert import template_from_dict


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = Path(__file__).with_name("burgers_rational_contract.json")
PREDECESSOR = ROOT / "benchmarks/matched/burgers-classical-01/sympy/receipt.json"


def source_paths():
    return (Path(__file__).resolve(), CONTRACT, Path(legacy.__file__).resolve(), PREDECESSOR)


def collect(directory: Path, base_revision: str):
    """Keep this new fixed strategy separate from the frozen separable experiment."""
    if re.fullmatch(r"[0-9a-f]{40}", base_revision) is None:
        raise legacy.CollectionError("base_revision must be a full lowercase Git SHA")
    contract_bytes = CONTRACT.read_bytes()
    contract = json.loads(contract_bytes)
    previous = json.loads(PREDECESSOR.read_text())
    worker = Path(legacy.__file__).resolve()
    worker_name = worker.relative_to(ROOT).as_posix()
    if legacy._sha256(worker) != previous["source_files_sha256"][worker_name]:
        raise legacy.CollectionError("worker differs from the preserved separable implementation")
    template_from_dict(contract["template"])
    if contract["solver"] != {
        "identifier": "sympy.dsolve",
        "hint": "1st_rational_riccati",
        "simplify": True,
        "timeout_seconds": 30,
    }:
        raise legacy.CollectionError("expected the declared rational-Riccati solver settings")
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "contract.json").write_bytes(contract_bytes)
    started = {
        "collection_receipt_version": 1,
        "strategy": contract["strategy"],
        "status": "started",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "base_revision": base_revision,
        "source_files_sha256": {
            path.relative_to(ROOT).as_posix(): legacy._sha256(path) for path in source_paths()
        },
        "environment": {
            "python_version": platform.python_version(),
            "sympy_version": legacy.sp.__version__,
            "mpmath_version": legacy.mpmath.__version__,
            "platform": sys.platform,
            "machine": platform.machine(),
        },
        "scope": contract["scope"],
        "problem_id": contract["problem_id"],
    }
    legacy._write_json(directory / "started.json", started)
    command = [sys.executable, str(worker), "_worker", str(directory.resolve())]
    try:
        process = subprocess.run(command, capture_output=True, timeout=30, check=False)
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
            outcome = json.loads((directory / "outcome.json").read_text())
    for name, content in (("worker-stdout.txt", stdout), ("worker-stderr.txt", stderr)):
        if content is not None:
            (directory / name).write_bytes(content)
    receipt = {
        **started,
        "status": outcome["status"],
        "outcome": outcome,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "files_sha256": {
            path.relative_to(directory).as_posix(): legacy._sha256(path)
            for path in sorted(directory.rglob("*"))
            if path.is_file()
        },
    }
    legacy._write_json(directory / "receipt.json", receipt)
    return receipt


def load_capture(directory: Path):
    """Bind content to this strategy's source closure; never replay solver output text."""
    record = legacy.load_capture(directory)
    receipt = json.loads((directory / "receipt.json").read_text())
    expected = {path.relative_to(ROOT).as_posix(): legacy._sha256(path) for path in source_paths()}
    if receipt.get("source_files_sha256") != expected:
        raise legacy.CollectionError("capture source closure differs from this strategy")
    if (directory / "contract.json").read_bytes() != CONTRACT.read_bytes():
        raise legacy.CollectionError(
            "captured contract differs from the declared rational strategy"
        )
    contract = json.loads(CONTRACT.read_text())
    if (
        receipt.get("strategy") != contract["strategy"]
        or receipt.get("problem_id") != contract["problem_id"]
    ):
        raise legacy.CollectionError(
            "capture strategy or problem identity contradicts the contract"
        )
    outcome = json.loads((directory / "outcome.json").read_text())
    if (
        not isinstance(outcome, dict)
        or receipt.get("outcome") != outcome
        or receipt.get("status") != outcome.get("status")
    ):
        raise legacy.CollectionError("capture outcome contradicts its retained result")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("collect")
    capture.add_argument("directory", type=Path)
    capture.add_argument("--base-revision", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    if arguments.command == "validate":
        load_capture(arguments.directory)
        print("Validated rational capture content/source identity; no mathematical replay")
        return 0
    receipt = collect(arguments.directory, arguments.base_revision)
    print(receipt["status"])
    return 0 if receipt["status"] == "materialized_pending_review" else 2


if __name__ == "__main__":
    raise SystemExit(main())
