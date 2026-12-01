# Reviewing saved evaluations in research CI

```bash
ftcheck demo demo
ftcheck policy demo/policy.json demo/comparison.json -o original-decision.json
ftcheck rescore demo/comparison.json demo/rubric.json -o revision.json
ftcheck policy demo/policy.json revision.json -o revised-decision.json
```

One candidate answer changes from `yes` to `YES`. The case-sensitive policy invocation exits 1. Rescoring with the documented case-insensitive rubric changes the same two records' policy result to exit 0.

| Exit | Decision |
|---:|---|
| 0 | Satisfied |
| 1 | Violated |
| 2 | Malformed input |
| 3 | Insufficient evidence |
| 4 | Incompatible conditions |

Supply one saved comparison per required category and an intended roster. A regression event is a strictly negative direction-adjusted row difference. Repeats count as observed events. Configure the maximum number of events, minimum scored fraction per category and the treatment of missing data and failures (`allow`, `violate` or `insufficient`). A run-level error can coexist with recovered scored pairs and still invokes the failure policy. Incompatible conditions take precedence over known violations, which in turn take precedence over unresolved evidence. Set `require_compatible: false` only when a descriptive policy can tolerate an unknown protocol.

Optional `noninferiority_margin` is a score difference on the declared scale. Sufficient independent representative units, a complete common roster and compatible conditions are required. The two-sided Hoeffding interval must lie above the negative margin. The confidence budget is divided across required categories. An interval overlapping the margin is inconclusive. Policy satisfaction describes only the specified research checks.

The rescoring API `finetunecheck.rescore.rescore(path, rubric)` compares recorded textual responses with recorded textual targets using exact equality or Unicode case folding after edge whitespace removal. It preserves earlier scores, actual response, source digest, original source reference, compound sample ID and the replacement rubric digest. Unsupported or previously failed observations remain unscored. Grading corrections change the scoring condition. Keep the original comparison and both rubrics with each analysis.

## Verify a study bundle

```bash
ftcheck study verify-bundle examples/bundle/manifest.json --expected-sha256 d8457267b5e7f226c5cf2e5f57c3d0117064487b9757d90800ca3aa0c080ce11
```

Use `ftcheck study record STRUCTURAL BEHAVIOURAL --manifest STUDY` with the actual precise and saved-comparison artifacts. Keep the two reports and their native logs inside one directory and run `ftcheck study bundle STUDY -o DIRECTORY/manifest.json`. Preserve the printed digest through an independent channel before moving the directory. The verifier checks the trusted manifest, complete artifact role set, bounded relative locations, file digests, schema versions, logical weight-content identities, effective evaluation settings, roster and source records. It reports logged scientific compatibility separately from byte verification. The logical specification hash uses compact Python JSON, sorted keys, finite numbers, UTF-8 and no terminal newline. File hashes cover exact stored bytes. Weight digests identify logical tensor content; tokenizer and configuration belong to separate evaluation settings. These checks cannot authenticate who ran an experiment. The conformance fixture combines a real two-coordinate synthetic tensor comparison with constructed evaluation observations.

The policy workflow can run as a required CI check. A minimal workflow is included in [examples/research-ci.yml](../examples/research-ci.yml).
