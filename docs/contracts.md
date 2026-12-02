# FineTuneCheck 3.0 interface contracts

The stable 3.x contract covers the documented commands, Python entry points and versioned JSON formats below. Existing fields keep their documented meanings within a schema version. Readers should tolerate additional output fields and check the schema ID before interpreting a document. For automation, consume the JSON or documented exit status. Terminal text and HTML layout may change.

| Workflow | Supported interface |
|---|---|
| Live evaluation and built-in probes | `ftcheck run`, `quick`, `compare`, `list-profiles`, `list-probes`, `version` and `--version`. Native result and metric schemas remain `2.0.0`. [Measurement rules](../VALIDATION.md) |
| Saved comparisons and trajectories | `ftcheck compare-saved` and `trajectory`. The result schemas are `finetunecheck.saved-comparison.v1` and `finetunecheck.trajectory.v1`. [Saved inputs](saved.md) · [Trajectory analysis](trajectory.md) |
| Monitor and judge reliability | `ftcheck monitor calibrate/evaluate` and `ftcheck reliability monitors/decisions/judge`. These commands consume versioned score, threshold, reference and decision files. [Monitor contracts](monitor.md) · [Reliability contracts](reliability.md) |
| Evidence and CI | `ftcheck demo`, `rescore`, `policy` and `study record/link/bundle/verify-bundle`. Bundle verification requires an independently retained manifest digest. [CI and bundle contracts](research-ci.md) |
| Optional stdio integration | `ftcheck serve` and its nine named MCP tools. Install the `mcp` extra. Tools that run a model also require its inference backend. |

The supported package-root Python exports are `EvalRunner`, `backward_transfer`, `capability_retention_rate`, `safety_alignment_retention`, `selective_forgetting_index` and `__version__`. Use `EvalConfig` from `finetunecheck.config` with the runner. The offline `finetunecheck.saved` module exports `ComparisonSpec`, `TrajectorySpec`, `compare_saved` and `compare_trajectory`. The documented offline functions also include `finetunecheck.monitor.calibrate/evaluate`, `finetunecheck.reliability.compare_monitors/compare_decisions/assess_judge`, `finetunecheck.rescore.rescore` and `finetunecheck.policy.evaluate_policy`.

The saved-evidence commands exit 0 when they complete successfully. A written report can describe incompatible conditions, missing results or insufficient evidence. Read its status before drawing a conclusion. Invalid arguments or rejected inputs handled by these commands exit 2. `ftcheck policy` uses 0 for satisfied, 1 for violated, 2 for invalid input, 3 for insufficient evidence and 4 for incompatible conditions. `ftcheck run --exit-code` exits 1 when a completed run reports `POOR`, `HARMFUL` or `INSUFFICIENT_EVIDENCE`.

Use the core package for offline evidence, the `inspect` extra for documented Inspect logs and the `inference` extra for Transformers and PEFT. Platform, hardware and upstream package availability govern optional accelerator and GGUF installations. [Install variants](../MIGRATION.md)

The `ftcheck research transfer` and `intervention` commands, their Python modules and evidence formats, the standalone Pythia study example, and the `--deep` analyses are experimental. Their interfaces and assumptions can change between minor releases. Reports describe the supplied cohorts, models, scoring rules and protocols. [Methods and limits](research.md) · [Scientific limitations](../LIMITATIONS.md)
