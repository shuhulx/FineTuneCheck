# Migrating to FineTuneCheck 3.0

## From 2.0.2 to 3.0.0

Use Python 3.11 or later. Python 3.10 cannot resolve the tested patched filelock dependency. The native result and metric schema IDs remain 2.0.0; the package version records the producer separately. Read existing native JSON through `ftcheck compare-saved`. Preserve archived results when applying replacement rubrics. The new SQLite JSON cache is populated by later runs; the previous cache format is ignored. CKA model comparisons now require aligned token IDs and attention masks.

Install the core package for saved evaluations and monitor reports. For live Transformers and PEFT runs, install `finetunecheck[inference]`. The inference and deep extras require PyTorch 2.15 or newer within the 2.x series. Install `finetunecheck[inspect]` for Inspect imports.

The experimental `ftcheck research` commands take explicit transfer or intervention manifests. Existing saved logs can still be compared through `ftcheck compare-saved`. A matched intervention study also needs recorded operator bindings and a hash-verified geometry report. [Input formats and examples](docs/research.md)

Automation should use documented JSON schema IDs and exit codes. [3.0 interface contracts](docs/contracts.md)

## Optional inference backends

If you previously installed `finetunecheck[all]` to obtain vLLM, use the `vllm` extra separately when platform-compatible wheels are available. The vLLM backend also works in a separately provisioned compatible environment with patched dependencies. vLLM 0.34.0 pins PyTorch 2.14.0, so the public index currently cannot resolve that version alongside the patched PyTorch requirement. Use the Transformers backend on these installations. [PyTorch advisory](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83) · [vLLM release metadata](https://pypi.org/pypi/vllm/0.34.0/json)

With the optional `gguf` or `all` extra, llama-cpp-python can install DiskCache 5.6.3, which has an unresolved advisory involving untrusted cache contents. FineTuneCheck disables the GGUF model cache by default. The dependency remains installed, and exposure depends on how it is used in your environment. The core package needs neither llama-cpp-python nor vLLM. GPU vLLM and GGUF execution were outside 3.0.0 release validation. [DiskCache advisory](https://github.com/advisories/GHSA-w8v5-vhqr-4h9v)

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
