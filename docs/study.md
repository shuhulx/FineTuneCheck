# Linking measured tensor changes to a saved evaluation

The link consumes a MergeLens precise-difference JSON report and a FineTuneCheck saved-comparison JSON report. It reads two local JSON files. Each producer works independently. The link command runs in the core FineTuneCheck installation.

When saving or importing an evaluation, retain its association with the exact weights evaluated. In the saved-comparison spec, supply the corresponding MergeLens logical tensor digest as `arms.baseline.weight_content_sha256` and `arms.candidate.weight_content_sha256`. An existing model registry or an independently verified execution record can supply this association. Copying a digest from an unrelated report does not establish that those weights were evaluated. Leave an unknown binding unknown.

```sh
ftcheck study record differences.json evaluation.json --manifest manifest.json
ftcheck study link manifest.json --json-out linked.json --html-out linked.html
```

The first command records the expected bytes of the source reports. The second checks them and produces a joint view with JSON Pointer references to the full reports. A mismatch, reversed roles or missing identity withholds the joint table. A mismatched view still includes the reason, the two expected roles and links to its sources. A file-integrity failure yields exit status 1 for the link command. Keeping a trusted copy of the manifest digest lets a later caller check it with `--expected-manifest-sha256`.

|Identity|Definition|
|---|---|
|Weight-content SHA-256|MergeLens's logical tensor digest for one role. It identifies the tensors covered by that digest algorithm, independently of shard layout. Model code, tokenizer, prompt formatting and inference settings can change with identical weights.|
|Evaluation source digest|SHA-256 over the original saved-log bytes, supplied by the saved-comparison importer. Source references identify records in those logs.|
|Comparison specification digest|SHA-256 of the two ordered roles, weights, normalized analysis rules, per-arm effective scientific settings, input selectors and measurement schema identifiers. The digest covers the intended comparison.|
|Execution ID|Fresh UUID for each recording or link operation. Repeating a specification creates a new execution ID.|
|Output artifact digest|SHA-256 over the exact source-report file bytes including whitespace, checked against the frozen manifest. Manifest source locations are relative to the manifest. Raw-log locations are the values reported by the importer.|
|Source references|Tensor and evaluation excerpts point into the source report arrays. The saved ledger provides the per-arm original record identifiers, outputs, explanations and errors.|

The specification uses compact, UTF-8 Python JSON with Unicode preserved, sorted object keys, finite JSON numbers, commas and colons without whitespace, and no final newline. Arrays retain their order. Integer and floating representations, including 1 and 1.0, can have different serialized bytes. Duplicate object keys are rejected. Interoperating producers must reproduce these bytes. This is a versioned application convention. Scientific configuration identifiers must be portable: use stable versions or content IDs for tokenizers and rubrics. The model locator is replaced by the role's weight-content identity. Local paths, timestamps, execution IDs, raw outputs, generated report digests and a specification's own digest are outside the logical specification.

Structural coverage and behavioural compatibility remain separate. A matched role binding can coexist with missing observations or insufficient statistical evidence. The table reports co-occurrence. Neither digest equality nor paired observations certify a training history or establish that a specific tensor caused a response change.
