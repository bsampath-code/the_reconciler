# Public release audit

## Scope and publication state

The earlier audit was written before Git initialization. For this authorized publication attempt, the project is now a local Git repository on branch `main`, with `origin` set to `https://github.com/bsampath-code/the_reconciler.git`. The target public repository was checked and is empty; no commit has been pushed as of this audit update. The challenge CSVs remain present locally and unchanged.

The audit inspected the project inventory, report schemas, aggregate evaluation results, unit-test fixtures, and data-dependent diagnostic code. In particular, the original nested evaluation JSON embeds record-level false-negative/false-positive details and is not safe to publish even though it also contains aggregate results. The safe aggregate fold metrics have been copied to `nested_evaluation_summary.json`; the original report stays local and unchanged.

## Safe to publish

- `README.md`, `.gitignore`, `claims.json`, `run.sh`, and `scripts/validate_publication.py`.
- Production source under `reconciler/`.
- Evaluation and benchmark source code. These scripts may read local datasets when deliberately run, but no data files are embedded in the source.
- `analysis/profile.py` and `data/check_format.py` as source. The profile script's data-derived output is ignored.
- Unit tests after replacing observed company-name fixtures and registry-shaped IDs with synthetic fixtures.
- `.github/workflows/ci.yml`, which runs compile checks, dataset-free unit tests, and publication validation only.
- Aggregate reports on the explicit allowlist in `.gitignore`: blocking benchmark and optimization metrics, evaluation methodology and summary reports, historical evaluation aggregates, matching aggregates, threshold experiment metrics, and this audit.

`claims.json` labels the primary metrics as nested cross-validation validation estimates. It reports pooled precision 96.65%, recall 78.65%, and F1 86.73%, with 1,297 TP, 45 FP, and 352 FN; macro candidate-generation recall is 97.51%. It includes the earlier 84.68% result only as an exploratory estimate with an explicit warning that configuration selection used the same validation set.

## Excluded from publication

- `data/register_a.csv`, `data/register_b.csv`, and `data/sample_key.csv`. They remain locally accessible and are ignored by Git.
- `matches.csv` and all generated match/candidate dumps.
- `reports/data_profile.md` and `reports/data_profile.json`, which contain raw-name examples, record-ID examples, sample pairs, and registry-field profiling details.
- `reports/error_analysis.md` and `reports/nested_evaluation_results.json`, which contain record-level examples and identifiers. The latter is sensitive even though most of its document is aggregate metrics.
- `analysis/inspect_blocking_labels.py`, which emits record IDs and raw record fields when run. The source remains local and is ignored.
- `local_only/production-benchmark.yml`, the previous full-data benchmark workflow. It is no longer under `.github/workflows/`, is ignored, requires local registry data, and can upload `matches.csv`; it is not part of public CI.
- `reports/production_benchmark.json`, `reports/production_performance.md`, `reports/environment_diagnostics.md`, and `reports/github_actions_benchmark.md`, which are local environment/performance notes and are not needed as public claims.
- Python bytecode, `__pycache__`, virtual environments, local credentials, temporary files, and generated outputs.

The `.gitignore` uses a report allowlist rather than allowing every report by default. The staged list for this release was checked against the allowlist and contains no protected paths. `scripts/validate_publication.py` fails if protected paths appear in the index. Never force-add ignored inputs.

## Workflow review

Only `.github/workflows/ci.yml` is active. It does not require datasets, run production matching, upload artifacts, or print dataset content. The previous production benchmark workflow is retained under ignored `local_only/` for local history. The aggregate metrics in this repository are validation results, not a production runtime result; the full production benchmark remains unverified.

## Remaining risks and release notes

- The Python publication validator could not be run locally because the authorized Windows environment has no usable Python interpreter. The public CI will run the validator on the pushed checkout.
- `.gitignore` can be bypassed with `git add -f`; a deliberate staged-file review is still required before a public commit.
- A public repository cannot be made safe retroactively if private CSVs are committed and pushed. Do not include datasets or `matches.csv` in the staged file list.
- The metrics reflect a relatively small, supplied label set and may not generalize. The aggregate score is not a calibrated probability.
- A prior candidate-generation-only run was reported at 62.6 seconds and approximately 1,005 MiB; full-candidate scoring and output writing were not included. The complete pipeline has not been verified under the 90-second limit.
- No `LICENSE` file is present. Select and add a license only after deciding the intended reuse terms.

## Authorized publication commands

The user approved publication to the exact remote. The staged paths were reviewed before commit. After commit, push without force so a remote-side change will stop the operation rather than be overwritten.

```sh
git status --short
git diff --cached --name-only
git commit -m "Initial release: Solvendo Problem A Reconciler"
git push -u origin main
```

The exact staged list and checks are recorded in the publication session; no LICENSE file is part of this release.
