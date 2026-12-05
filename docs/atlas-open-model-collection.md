# Open-model Atlas collection

Natural-candidate batches are declared before inference. A batch manifest fixes
the model revision, generation settings, PDE cases, domains, conditions, and
expected field names. This prevents choosing only outputs that make one checker
look favorable.

The first batch is
`experiments/atlas_batches/qwen3_1_7b_batch01.json`. It contains eight cases
covering elliptic, parabolic, hyperbolic, nonlinear, dispersive, parameterized,
two-dimensional, and coupled problems.

## Environment

Install the collection environment separately from the core library:

```bash
python -m venv .venv-collection
.venv-collection/bin/pip install -r requirements/atlas-collection.txt
.venv-collection/bin/pip install -e .
```

Model weights and run transcripts can be large. Keep them outside the Git
checkout, such as in a cluster scratch directory.

## Generate once

```bash
python -m experiments.collect_atlas_batch generate \
  experiments/atlas_batches/qwen3_1_7b_batch01.json \
  --run-directory /path/to/scratch/qwen3-1.7b-batch-01
```

Generation is greedy and the manifest pins a full model revision. Each case is
written immediately. Before any optional import, model lookup or model load,
the collector checks **every retained declared-case transcript** against its
batch/case IDs, model metadata, generation settings and exact prompt. It also
requires the recorded offset-aware timestamp, runtime version and string
response. JSON must be unambiguous UTF-8: duplicate fields and non-standard
constants are rejected. A malformed or conflicting transcript stops the run
before any missing case is generated; the error names the offending file.

Matching transcripts are skipped without rewriting their bytes. If all cases
are present, the command completes without collection dependencies or network
access. Empty, whitespace-only and unparseable responses remain completed
attempts and are not regenerated. The materializer accounts for those answers
as separate rejection outcomes. A resumed run may use a different Transformers
version for missing cases; each transcript retains its own recorded version.

Use one writer per run directory. Resume validation assumes stable files and is
not a concurrent-writer or hostile-filesystem guarantee. Its scope is retained-
metadata consistency, not authenticated execution or full manifest identity:
historical transcripts do not bind a complete problem-object digest or retain
the tokenizer/chat-template bytes. Keep the original manifest and environment
receipts; do not repair a conflicting transcript or rerun a frozen attempt to
make it pass validation.

On a compute node without network access, first download the pinned snapshot on
a connected host into the same Hugging Face cache. Then add
`--local-files-only` to the generation command. The collector resolves the
cached snapshot directory and rejects it unless its name is the manifest's full
revision, so offline execution keeps the same revision check.

Do not edit model responses. Do not rerun a case because its answer is
mathematically inconvenient. If a response cannot be parsed, retain the
transcript and publish the `not_materialized` outcome in the collection report.

## Materialize records

```bash
python -m experiments.collect_atlas_batch materialize \
  experiments/atlas_batches/qwen3_1_7b_batch01.json \
  --run-directory /path/to/scratch/qwen3-1.7b-batch-01 \
  --atlas corpus/community \
  --rejections results/qwen3-1.7b-batch-01-rejections \
  --report results/qwen3-1.7b-batch-01-collection.json

pdecert corpus validate corpus/community
```

The materializer accepts only the declared model, revision, settings, prompt,
case identifier, and fields. It preserves the decoded response byte-for-byte as
`raw-output.txt`. Surface extraction may remove a leading assignment and
normalize `^` or Unicode pi; it does not repair mathematics.

If a transcript cannot become a record, the materializer copies its original
JSON bytes into the required rejection archive and records both transcript and
raw-output hashes. A repeated run refuses to replace a different archived
transcript.

Every materialized record remains `pending`. Run human review under
`corpus/LABELING.md` before exposing verifier or baseline outcomes to the
reviewer. Collection success, parseability, and mathematical validity are
separate questions.

## Test resume without inference

From a core/dev checkout, run:

```bash
python -m pytest tests/test_collect_atlas_batch.py
```

The tests use explicitly synthetic transcript fixtures. They exercise a complete
resume through the actual CLI, conflicting or malformed metadata, byte-preserved
unparseable answers, and failure before model setup when a later transcript is
invalid. A separate mock-model test checks that only missing cases are generated;
it is not an integration test of Transformers or a new natural collection run.
