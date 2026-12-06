# Capturing a Burgers symbolic-solver output

This experiment captures one actual [SymPy `dsolve` attempt](https://docs.sympy.org/latest/modules/solvers/ode.html#sympy.solvers.ode.dsolve)
for a supplied traveling-wave reduction of the existing Burgers problem. It uses
established ODE solving; no new solver method or unguided PDE discovery is claimed.
The previously exposed manufactured problem and supplied ansatz substantially
constrain the answer. This is not a fresh holdout or a naturally occurring failure.

The [collection contract](../experiments/burgers_symbolic_contract.json) fixes
the task, input, hint, admission rule, deadline and no-retry policy before the
recorded attempt. The existing trained PINN, training sources and historical
reports stay unchanged. This collection is independent of the pending callable
Atlas intake; joining it into that Atlas remains a separate integration step.

## Retained attempt

The [single attempt](../benchmarks/matched/burgers-classical-01/sympy/receipt.json)
on Python 3.12.13 / SymPy 1.14.0 failed with `NotImplementedError`:
`Initial conditions produced too many solutions for constants`.
It returned no equation or candidate, so no raw equation, derived case,
annotation or PDE verification report exists. Input, error, timestamps,
environment and source hashes are preserved. No alternate hint was tried.
This is a failed solver invocation, not evidence that the task has no solution.

## Mathematical scope

The original task is `u_t + u*u_x - u_xx/10 = 0` on `[-1,1] × [0,1]`, with
initial trace `1/2-tanh(5*x)` and boundary traces obtained from
`1/2-tanh(5*(x-t/2))` at `x=-1,1`. All four classical strong-form obligations
remain represented by the trusted template.

With the **supplied** ansatz `u(x,t)=U(z)`, `z=x-t/2`, `nu=1/10`, `c=1/2`,
integration gives

```text
nu*U'' = (U-c)*U'
nu*U'  = U**2/2 - c*U + C
```

The prescribed initial trace gives `U(0)=1/2`, `U'(0)=-5`, hence `C=-3/8`.
The solver receives exactly the separable IVP
`U' = 5*U**2 - 5*U - 15/4`, `U(0)=1/2`. Its returned field is not supplied as
an answer. The original rectangle maps to `z in [-3/2,1]`; a reduced ODE result
alone is not a full PDE or domain certificate.

Weak or entropy solutions, inviscid shocks, irregular geometries, solution-error
bounds and general Burgers solving are outside this experiment's scope.

## Collect and inspect

Run from a checkout with core PDECert installed. PyTorch, model downloads,
credentials and cluster compute are unnecessary for symbolic collection.
Choose a new destination; an existing path is rejected before solving:

```bash
python -m experiments.collect_burgers_symbolic collect /tmp/new-burgers-capture \
  --base-revision "$(git rev-parse HEAD)"
```

Only if collection materializes a record, validate that record's capture:

```bash
python -m experiments.collect_burgers_symbolic validate /tmp/new-burgers-capture
```

`base_revision` is the caller-declared parent revision, not authenticated
execution provenance. The receipt also records the exact collector/contract
source hashes, runtime versions and actual timestamps. For collection from
uncommitted source, those hashes identify the new files; retain their eventual
commit separately. An unavailable immutable SymPy package revision remains null.

The parent reserves a new directory and freezes the contract and start receipt
before launching a trusted worker. A 30-second worker wall-clock limit covers
imports, solving and materialization; it is not an end-to-end collector deadline,
memory limit or security sandbox. Use a stable checkout and one writer per
capture directory. The worker executes project code, never generated source.

The worker saves the exact UTF-8 bytes of `sstr(returned_object)` before admission,
without adding a newline, rewriting the answer or checking whether it is correct.
Only one explicit `Eq(U(z), rhs)` without unresolved constants/functions or
unevaluated derivatives/integrals is admitted. Materialization substitutes only
`z -> x-t/2` into that live RHS, then uses the public restricted candidate parser.
The raw equation text is never reparsed with `eval` or unrestricted `sympify`.

An admitted return becomes a version-one modular symbolic record with raw output,
derived `case.json`, origin and **pending** annotation. Solver errors, implicit
or unsupported returns, worker failures and timeouts are retained separately;
observed partial stdout/stderr are saved with availability stated for timeouts.
There is no alternate hint, branch selection, known-field substitution or
success-gated retry. A failed attempt remains evidence; do not delete or repair
it to obtain a more convenient result.

The collection command exits 0 only when materialization completes and 2 for a
retained failure/unsupported attempt. Materialization success is not a proof or
human label. Validation checks receipt inventory/digests, the public record
contract and consistency with the captured task; it does not authenticate the
run, prove raw-to-field transcription or replay the mathematics.

## Evaluate separately

For a materialized capture, evaluate the derived candidate against the complete
trusted task:

```bash
pdecert verify /tmp/new-burgers-capture/sympy-burgers-traveling-wave-01/case.json \
  --symbolic-timeout 2 --output /tmp/new-burgers-evaluation.json
```

Exact evidence applies only to that symbolic candidate. Generator and verifier
both use SymPy, so their agreement is correlated CAS evidence, not independent
formal or rigorous-backend reproduction. A proof still depends on the represented
obligations and domain checks; an undecided identity remains inconclusive.

The existing independent trained weights can be evaluated with the optional
autodiff environment through `python -m experiments.trained_burgers_pair`.
Its hand-declared analytical control stays distinct from any future solver-generated candidate.
Callable samples can empirically refute or remain inconclusive; no symbolic
result transfers to the PINN and no residual alone bounds solution error.

Run contributor checks with:

```bash
python -m pytest tests/test_burgers_symbolic_collection.py
```

Synthetic controls test exact/invalid candidates, unsupported results, timeout
and failure preservation, digest/task tampering and overwrite rejection. Those
fixtures are not natural outputs. Independent corpus labels, typed Atlas joining
and broader benchmark evidence remain required; this capture alone does not
complete the natural-pair release milestone.
