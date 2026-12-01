# Limitations

The following conditions limit interpretation of the reported measurements.

- The bundled probes are small smoke tests, not representative benchmarks.
- LLM judges can be biased and sensitive to wording. Review important samples yourself.
- The safety check looks at refusal and over-refusal patterns; it does not prove alignment or deployment safety.
- ROUGE-L measures word overlap, not whether a summary is true.
- An interval on paired scores addresses sampling uncertainty under the stated independence assumptions. Small samples can yield nearly uninformative bounds.
- Cache reuse needs an immutable model revision or a complete local fingerprint. The cache directory is trusted local storage: malformed entries are discarded, but valid-looking entries are not cryptographically signed.
- Deep-analysis signals are experimental correlations. They cannot tell you what caused a regression.
- Before shipping, add domain evaluation, red teaming, human review, and production monitoring that fit your use case.

The numeric judge extracts the last number on the final nonempty line. A truncated derivation can receive credit when an intermediate quantity matches the reference. Keep outputs and token limits with reported scores. Model-specific chat templates can also change the input seen by each model. Predictive token ECE and judge agreement with humans measure different quantities.
