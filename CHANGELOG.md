# Changelog

## Unreleased

- `quietcycle.learning.comparison.paired_bootstrap` compares two models' scores on the same cases.
  Each person counts once: it averages each person's score differences, resamples people rather
  than cases, and gives a percentile interval for the mean over people, with how many people each
  model scored lower for. The arithmetic is exact and the draws come from SHAKE-256, so the same
  inputs and seed give the same result on every platform and Python version. Nothing calls it yet.
- `quietcycle.learning.split` decides which people and data a benchmark develops on and which
  queries it tests: new users by a seeded SHAKE-256 hash of the identifier, returning users (with an
  event before it) by a calendar cutoff, or both. A development case is accepted only if the
  person's development data alone rebuild it exactly, label included. Nothing calls it yet.
- `quietcycle.learning.audit` keeps a hash-chained log of development attempts and test reads. A test
  partition is read once per protocol and per data, never after its data were scored in development,
  and nothing is recorded for either afterwards. Keep `log_head` elsewhere. Nothing calls it yet.
- The audit log refuses a record that would take it past the 16 MiB it can read back, names its lock
  after the real file, so a path through a symbolic link shares the lock, and also cuts back a write
  interrupted by an exception other than OSError.
- `quietcycle.learning.coverage` checks prediction intervals against censored outcomes. A case is
  covered when every length its labels allow is inside the interval, missed when none is, and
  otherwise undetermined, which bounds coverage over the cases given without assuming why an outcome
  was censored. Cases that `outcome_bounds` refuses and abstentions are left to the caller to
  count. Exploratory only; nothing calls it yet.
- `quietcycle.learning.scoring.tail_log_score` scores a daily forecast whose days after the last
  share one hazard, so the residual mass spreads geometrically over all later lengths and no
  outcome's bounds need coarsening. The forecast must give each of its days and its residual some
  mass; the score is then finite. It is exact until the final division and logarithm. Nothing
  calls it yet.
- `log_score` keeps the last bits of a score whose probability is below the smallest normal float:
  it scales the ratio near 1 before taking the logarithm, instead of subtracting the logarithms of
  its numerator and denominator.

- CI also runs every check on Python 3.11 with the lowest versions that `pyproject.toml` allows
  for the package and its extras, pinned in `constraints-lowest.txt`.

- The lower bounds in the `dev` extra rise to pytest-cov 7 and build 1.2.1. With pytest-cov 6,
  `pytest --cov` on this test suite ends with an internal error after the tests pass. Build 1.2.0
  was yanked from PyPI.
- `learning.landmarks.outcome_bounds` gives the cycle lengths the labels allow for a landmark's
  outcome: one length for `exact`, a lower bound for `outcome-right-censored`, and a lower and an
  upper bound for `outcome-interval-censored`. Only no-onset reports still visible at the labels
  cutoff raise the lower bound. Any other outcome raises its code. Existing codes and outputs do not
  change.
- `quietcycle.learning.life_table` fits a pooled life table from complete cycle lengths
  (`life-table-shrinkage-v1`, exact arithmetic) and forecasts from the landmark day with those
  hazards shrunk toward the person's clean history, the same history a landmark selects. It is a
  comparator for an event-time benchmark, not a model of anything but cycle length. Its training
  lengths carry no dates, and leaving out cycles still open makes long cycles look rarer.
- `quietcycle.learning.scoring` scores a daily forecast against an outcome given as a lower and an
  optional upper cycle length, so that right-censored and interval-censored outcomes count. The
  probability is exact; the log score is a float, accurate also for probabilities near 0 and near 1.
  Bounds that would divide a nonzero residual mass among days are refused, and so is an outcome
  before the forecast's day. Nothing calls it yet.
- `quietcycle.learning.survival` holds an exact daily forecast of the cycle length from an elapsed
  day on: the mass of each day starting today, and a residual mass that is never renormalized. It
  also builds a pooled life table, with a Jeffreys prior on each day's hazard, and personal hazards
  shrunk toward it.

## 0.4.1 (2026-11-22)

- `outcome-already-known-at-landmark` asks whether a snapshot at the landmark cutoff held the anchor
  and the next onset with their current dates. It compared the cutoff with the `available_at` of
  their newest versions, so an onset already visible at the landmark cutoff and revised later, with
  the same date, fell through to a later row, such as `exact`, `label-excluded-from-history` or
  `outcome-interval-censored`, in `landmark_attempts` or in `label_landmark` given a landmark built
  from other data. `build_cases` never reaches this case: a next onset visible at its query makes
  the landmark fail.

- Labels read each event on the date of its own offset (`docs/CONTRACT.md`), not the query's. A next
  onset recorded on its own date in a different offset, after travel or a summer-time change, was
  rejected as `label_available_before_event`; and any event dated after the labels day at the
  query's offset, but visible at the labels cutoff, rejected the case as `event_after_query_date`,
  even when it came after the outcome. The labels snapshot is now read on the local day at +14:00,
  or on the UTC day when that is past 2200-12-31, so `label_landmark` no longer reports
  `label_date_outside_domain`; and a `LabelledCase` is invalid only when its outcome date had not
  begun in any offset by `outcome_known_at`. `build_cases`, `label_landmark` and
  `landmark_attempts` now label these cases, so a fit on such data can change; 0.4.0 rejects the
  new cases. `dataset_inventory` still reads its labels day at `utc_offset_minutes`, and
  `landmark_attempts` still rejects a labels cutoff whose day at that offset is past 2200-12-31.

- `SECURITY.md` gives the private route for vulnerability reports, GitHub's private vulnerability
  reporting, instead of asking for one to be set up before the repository is public.
  `docs/RELEASING.md` says that the repository is public but not published to PyPI.

- Every CI job runs `twine check --strict` and the synthetic learning benchmark, and fails if the
  benchmark changes `evidence/`. The Linux jobs also run the selected mutations. These used to run
  only in the local release checks.

- `scripts/check_artifacts.py`, `run_mutations.py`, `generate_contracts.py` and
  `benchmark_learning.py` name UTF-8 for every text file they read or write, and a test checks
  this. They used the locale's encoding, such as cp1252 on Windows. `check_artifacts.py` writes a
  module containing its temporary path, which Python reads as UTF-8, so a non-ASCII path, such as
  a user name with an accent, made it fail. Their output does not change.

- `fit` raises `InputError("ridge_penalty_too_large")` instead of `ValidationError`
  (`schema_validation_failed` in the CLI) when a ridge penalty has 82 digits or more, which makes
  its candidate name longer than 96 characters. The `ValidationError` carried the name, and so the
  penalty. Errors that `fit` raised before reaching that candidate, such as the exact-arithmetic
  budgets for a penalty of over a thousand digits, keep their precedence, and penalties of up to 81
  digits fit as before.

- `quiet-cycle run` and `quiet-cycle import` reject, with `option_not_for_format`, an option that
  the chosen `--format` does not use: `--mapping` outside `csv`, and `--subject-map`,
  `--imported-at`, `--source-id` and `--utc-offset-minutes` outside `fhir-r4`. Such options used to
  be ignored, so `--imported-at` given with `json`, `jsonl` or `csv` was not applied to the events.
  For those formats, set `imported_at` in the records or in the CSV mapping's `defaults`.

- A learned forecast abstains with `feature_name_too_long` instead of raising `ValidationError`
  when an `untrained-feature.` or `clipped.` issue for a long symptom name would exceed 96
  characters, and `fit` raises `InputError("feature_name_too_long")` instead of `ValidationError`
  when a `missing.` term a candidate would use is that long (see `docs/TRAINING.md`). Forecasts and
  fits that succeed today are unchanged, and so are the errors that a fit raised before reaching
  that term.

- `from_v1` and `migrate-v1` report an invalid `imported_at` as `invalid_import_time`, the code the
  FHIR adapter uses, instead of raising `ValidationError` with the supplied value
  (`schema_validation_failed` in the CLI). It is now checked even when there are no events, after
  the request itself, so a migration without events no longer accepts an invalid time.

- `from_v1` and `migrate-v1` report a deleted v1 event without `kind` as `schema_validation_failed`
  with its position, as for an event that is not deleted, instead of raising `KeyError`.

- `CSVAdapter` reports a default `kind` that is not hashable, such as a list, dict or set, as
  `schema_validation_failed` with the row number, as it already did for other values of the wrong
  type, instead of raising `TypeError`.

- `scripts/check_artifacts.py` runs Python and Node.js by absolute paths. When either was found
  through a relative `PATH` entry, the script failed with `FileNotFoundError` once its subprocesses
  ran in the temporary workspace.

- `scripts/check_artifacts.py` and `scripts/check_repository.py` exit with an error when assertions
  are disabled (`python -O` or `PYTHONOPTIMIZE`). Their checks are mostly `assert` statements, so
  they used to report passes without running them. `check_artifacts.py` also runs its
  subprocesses without `PYTHONOPTIMIZE`, which `python -E` would otherwise ignore only in itself.

- `scripts/check_repository.py` reads Markdown and `pyproject.toml` as UTF-8, so it no longer fails
  under a locale whose default encoding is not UTF-8, such as cp1252 on Windows. CI now runs it.

- CI pins `actions/checkout` v7.0.1 (`3d3c42e`) and `actions/setup-python` v7.1.0 (`6d4fd22`), which
  target Node.js 24. The v4 and v5 pins target the deprecated Node.js 20, so every job warned that
  they were being forced to run on Node.js 24. The 0.4.0 test report and
  `evidence/actions-pins.json` still describe the run with the old pins.

## 0.4.0 (2026-11-15)

- Compatibility: a forecast from `MultiFactorPipeline.run` is `learning-1.1` when the subject's
  snapshot is valid and its visible events include an input the spec never reads; a bleeding or
  check-in report is always such an input. Fit requests and models with `unit_rules` are
  `learning-1.1` too. Readers that accept only `learning-1.0`, such as 0.3.0, reject these
  documents; all other learning documents are still `learning-1.0`, and the event wire version is
  still 2.0.

- CI installs the test-only `reference` extra (NumPy), fails when any test is skipped
  (`--fail-on-skip`) and runs every check even after an earlier one fails.

- `landmark_attempts` counts, for each elapsed day, the landmark queries a live scheduler would have
  made, how many were eligible, each rejection code, and the outcome code of each attempt made
  before the labels cutoff.

- `dataset_inventory` counts what each subject's snapshot at a labels cutoff holds (onsets, intervals,
  chains, availability, measurement streams and rejected samples, unused inputs) before fitting.

- Rejected labels say which outcome was observed, checked in the order of the table in
  `docs/TRAINING.md`. `right-censored-no-known-outcome` and `unconfirmed-label-continuity` are gone;
  such cases get the first matching code, such as `outcome-right-censored` (an explicit no-onset
  report reaches the landmark day), `outcome-not-observed`, `outcome-interval-censored`,
  `label-excluded-from-history` or a conflict code. Reports that bear on the outcome follow the
  `make_landmark` rules; a continuity claim that names the wrong onset or skips the next one, or a
  second onset on the anchor date, is rejected, and some such cases were labelled exact before. Bad `cohort` or `data_kind` fails the call.

- `label_landmark` and `build_cases` compare `labels_cutoff` as an instant, not as text. A cutoff
  equal to or earlier than the landmark cutoff now fails with `label_cutoff_not_later`; depending
  on its spelling it could be recorded as `right-censored-no-known-outcome`, `incomplete_day`,
  `anchor-revised-after-prediction` or `event_after_query_date`. A later cutoff written with a
  negative offset is no longer rejected. A cutoff that is not a valid instant in 1900-01-01 to
  2200-12-31 raises `invalid_labels_cutoff`, which `build_cases` raises once even when there are
  no queries. A valid cutoff whose local day at a query's offset is after 2200-12-31 gives
  `label_date_outside_domain`, which `build_cases` records for that case.

- `MultiFactorPipeline.run` names the visible input kinds the model's spec never reads in
  `LearnedPrediction.unused_inputs` (names only). Such forecasts are `learning-1.1`.

- `LandmarkSpec.unit_rules` declares unit conversions for new measurements. The rules are stored
  and hashed with the model, so training and every forecast convert the same way. Documents that
  use them are `learning-1.1`; documents without them are unchanged `learning-1.0`.
  `make_landmark` reports landmark validation failures as `InputError`. A spec whose derived feature
  names would exceed 96 characters (metric names over 77, symptom names over 81) is rejected with
  `feature_name_too_long`; such a spec could not produce a valid landmark. A metric listed in `metrics`
  that has a unit rule is limited to 59 characters, so that its forecast issue names stay valid.

- Published JSON Schemas state tuple limits as `minItems`/`maxItems`. They used `minLength`/
  `maxLength`, which JSON Schema applies only to strings. Runtime validation is unchanged.

- `scripts/check_artifacts.py` resolves its temporary directory, so it works behind a symlink
  (macOS `/var`), with Windows short names and with `TMPDIR=.` on Python 3.11, and it exits non-zero
  when a check is skipped.

## 0.3.0 — 2026-09-17

- Add causal fixed-landmark construction, explicit later labels and rejected-case accounting.
- Add exact regularized residual training, held-out blending/selection and separate conformal calibration.
- Add typed JSON model artifacts, prediction explanations and held-out evaluation with abstentions.
- Add fit/forecast/evaluate CLI commands, eleven schemas and optional model-bound HTTP forecast route.
- Check direct landmark scope as well as raw pipeline scope; certify exact ridge normal equations.
- Add synthetic signal/noise/drift stress cases without claiming clinical performance.
- Put the actual implemented formulas and applicability conditions in README.
- Preserve event wire version 2.0; learning artifacts use learning-1.0.


## 0.2.0 — 2026-09-17

Replaced the website-centered JavaScript deliverable with an embeddable Python SDK.
Added typed event contracts, JSON/JSONL/CSV/records/FHIR-subset import, exact unit
normalization, versioned knowledge-time snapshots, injectable feature/predictor
protocols, JSON CLI, optional OpenAPI HTTP adapter, packaged schemas, and wheel/sdist.
Connected normalized measurements to a caller-parameterized duration research model.
Removed the frontend and browser requirement. Preserved 0.1.0 model behavior for
explicitly equivalent requests and kept its source only as a regression reference.
Contract 2.0 is not wire compatible with 1; an explicit migration adapter is included.

This is an alpha engineering handoff, not a clinical release or a PyPI publication.
