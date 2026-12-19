# Evaluation and recovery

Run the following checks from an R-FDI checkout. Each release has its own frozen inputs, decision and evidence. Preserve them when comparing results across versions.

```bash
cd "$(git rev-parse --show-toplevel)" || exit 1
test -f .rfdi-workspace-root || exit 1
export PYTHONPATH=src
python -m unittest discover -s tests
python scripts/verify_evidence.py
python scripts/verify_v2_committed_evidence.py
python scripts/verify_release_lineage.py
```

The last command checks the release ancestry and the files protected by each release. Use a full clone with tags. These commands check committed evidence without reopening the held-out data.

## Evaluation boundaries

- Measure extraction quality, calibration, out-of-distribution performance, critical false accepts, residual risk at each coverage level, review load, latency and cost separately.
- Keep raw, normalized and reviewed field values traceable. Reconcile amounts with `Decimal` and send ambiguous monetary values for review.
- Treat document text as untrusted input. Validate model outputs against the schema and enforce action limits in application code.
- Select methods on development data. Freeze the method before authorizing a final evaluation and retain negative decisions.

## Recovering an experiment

Use the phase states in [the original workflow](../WORKFLOW_STATE.json) to locate incomplete steps. The [original runbook](RUNBOOK.md) records the initial machine layout. Resolve its checkout paths from `git rev-parse --show-toplevel` and its home paths from `$HOME`. V2 places its virtual environments under `$HOME/.local/share/rfdi-runtime/venvs`.

Verify CUDA on the host before running a deep model. If that check fails, record `BLOCKED_ACCELERATOR`. Acquire restricted datasets through their official channels and keep credentials and weights out of Git. Live AWS evaluation requires approval, credentials and a positive `RFDI_AWS_BUDGET_USD`. Report modeled costs separately.

The [V3 reproduction instructions](../reports/v3/REPRODUCIBILITY.md) cover the later evaluation. The original [specification](../MASTER_EXECUTION_SPEC.md) and runbook are fixed inputs to the release integrity checks.

## Runtime directories

The V3 API and standalone worker share a SQLite queue and object store. Both use
`$HOME/.local/share/rfdi-runtime/v3-service` by default. Set `RFDI_V3_SERVICE_ROOT`
to the same absolute directory in both processes to reuse an existing store.
If a standalone worker previously used `/runtime`, set that value explicitly.
The [V3 Compose configuration](../configs/v3/docker-compose.yml) already does so.

The V3.2 analysis accepts `--runtime-images DIR` for the original V3.1 development
corruptions. Its default is `$HOME/.local/share/rfdi-runtime/v3_1/robustness/images`.
Changing the directory does not establish the identity of the inputs. Verify the
original images before running any analysis in a separate output directory.
