# Migrating to FineTuneCheck 3.0

## From 2.0.2 to 3.0.0

Use Python 3.11 or later. Python 3.10 cannot resolve the tested patched filelock dependency. The native result and metric schema IDs remain 2.0.0; the package version records the producer separately. Read existing native JSON through `ftcheck compare-saved`. Preserve archived results when applying replacement rubrics. The new SQLite JSON cache is populated by later runs; the previous cache format is ignored. CKA model comparisons now require aligned token IDs and attention masks.

The experimental `ftcheck research` commands take explicit transfer or intervention manifests. Existing saved logs can still be compared through `ftcheck compare-saved`. A matched intervention study also needs recorded operator bindings and a hash-verified geometry report. [Input formats and examples](docs/research.md)

## Earlier changes in 2.0

Most existing CLI and Python usage still works in 2.0.0. The important difference is that missing
or incomplete results are now reported plainly instead of being folded into a normal score. The
old single-target field remains available as an alias.

## What to update

- Prefer `target_tasks=[...]`. `target_task` still maps to the first target.
- Configure LLM judging with `JudgeConfig` or `--judge provider:model`. Evaluated models are rejected as judges.
- Handle `NOT_RUN`, `ERROR`, `INCOMPATIBLE`, `INSUFFICIENT_SAMPLE`, and `INSUFFICIENT_EVIDENCE` in code that reads results.
- Use ROI keys `target`, `retention`, `safety`, `selectivity`, and `bwt`. The old `target_improvement` and `general_retention` aliases are migrated.
- Install `finetunecheck[inference]` for Transformers/PEFT or another backend extra. Core metrics and reports no longer require the inference stack.
- Supply an external isolated `Executor` for code tests. Host Python execution is no longer available.

Result JSON now records the package and schema versions along with probe, judge, generation,
backend, execution, and cache details. BWT is higher-is-better, target change is the fine-tuned
score minus the base score, CRR is undefined when the base score is zero, and missing results do
not receive perfect points.
