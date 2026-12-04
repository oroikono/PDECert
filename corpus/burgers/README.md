# Burgers callable Atlas intake

This Atlas v2 directory admits one previously trained Burgers PINN through the
public corpus interface. The artifact is a byte-identical copy of
[`benchmarks/matched/burgers-classical-01/pinn.json`](../../benchmarks/matched/burgers-classical-01/pinn.json).
Its record ID is `trained-burgers-pinn-01`; its original artifact ID and
`problem_id: burgers-traveling-wave-classical-01` are preserved.

This is a separate Atlas so the existing Fisher--KPP Atlas, its population and
its digest-bound reviews/reports remain unchanged. The annotation is `pending`,
with no verdict, failure label or annotator assigned.

## Mathematical and evidence scope

The candidate-free template represents
`u_t + u*u_x - u_xx/10 = 0` on `x in [-1,1]`, `t in [0,1]`, with classical
strong-form semantics. Its initial condition is `u(x,0) = 1/2 - tanh(5*x)`;
both boundary traces come from `1/2 - tanh(5*(x-t/2))` at `x=-1` and `x=1`.
All four obligations are represented explicitly.

The analytical expression was hand-declared in the existing fixture source.
Its original creation timestamp was not recorded, and there is no generator
output to preserve. It is used here as an equation-fidelity test control;
no symbolic Atlas record is introduced. The existing
[trained-pair example](../../docs/trained-callable-pairs.md) keeps that analytical
control and the separately trained PINN distinct.

Callable evaluation uses CPU float64 automatic differentiation and deterministic
finite samples. It may return an empirical `REFUTED` witness or `INCONCLUSIVE`;
sampled success cannot produce a proof. The ordinary evaluator may stop after
its first refutation, so represented conditions are not necessarily all checked
in a refuted report. Weak/entropy solutions, inviscid shocks, irregular domains,
continuous-domain certification and residual-to-solution-error guarantees are
outside this intake's scope.

## Provenance and integrity

The original version-1 integrity receipt remains unchanged in the benchmark
directory. This bundle's **derived** version-2 envelope:

- preserves its artifact/configuration/weight digests, base revision and three
  historical source hashes;
- points `artifact_path` at the byte-identical Atlas copy;
- maps recorded `euler_job_id: 11931023` to
  `training_run: {executor: euler, run_id: '11931023'}`; and
- additionally binds the original receipt's bytes as a derivation source.

The new template has its own record-file digest. It is not inserted into the
historical training-source inventory. The origin timestamp and Torch version
are copied from the recorded artifact (`2026-08-27T07:28:27.342488+00:00`,
`2.5.1+cu121`); no new training run is claimed. `origin.input` describes the
recorded configuration and import paths. It is not a recovered original CLI
invocation, which is unavailable.

Atlas validation checks transport identity and compatibility without PyTorch.
Repository integrity validation additionally checks every named source file.
Neither check independently establishes that the recorded training occurred or
that the candidate is correct.

## Validate and reproduce

Run from a checkout with PDECert installed from that source revision:

```bash
pdecert corpus validate corpus/burgers
python -m pytest tests/test_burgers_atlas.py
```

Core-only tests cover byte preservation, receipt derivation, mathematical task
encoding, tampering, incompatible coordinate order, unsupported semantics and
baseline abstention. The numerical replay test needs the optional autodiff
extra and also runs in the autodiff CI matrix.

With `pip install -e '.[autodiff]'`, evaluate the frozen artifact without
retraining or downloading a model:

```bash
output_dir="$(mktemp -d)"
pdecert corpus evaluate corpus/burgers --callable-tolerance 0.001 \
  --samples-per-axis 7 --output "$output_dir/evaluation.json"
pdecert corpus baseline corpus/burgers --method fixed-collocation \
  --output "$output_dir/baseline.json"
pdecert corpus compare-reports "$output_dir/evaluation.json" \
  "$output_dir/baseline.json" --atlas corpus/burgers \
  --output "$output_dir/comparison.json"
```

Fixed collocation and direct SymPy currently return structured `unsupported`
rows for this callable. Comparisons retain that abstention beside native
empirical evidence, without an aggregate verdict or accuracy score.

The replay test compares the historical witness's coordinates within `1e-12`
and residual within `1e-10`, at the original `1e-3` evaluation tolerance and
seven samples per axis. It checks numerical reevaluation of unchanged weights,
not bitwise reproduction of the historical optimization trajectory. Retain the
new runtime versions and complete report when replaying on another platform.

To prepare an independent review, use the ordinary review protocol and a new
private destination; no completed review is supplied by this intake:

```bash
python -m experiments.review_corpus corpus/burgers \
  --output private-reviews/burgers-review.json
```
