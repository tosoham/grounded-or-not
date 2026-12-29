# Grounded or not

Build a Python CLI that checks an AI answer against a short English support
policy. A reviewer should be able to run it with one command, find the exact
words behind each verdict, and see which required facts the answer left out.

## 1. Define the CLI

Run these commands from the repository root. Both inputs are UTF-8 text files.

```sh
python3 checker.py examples/policy.txt examples/mixed.txt
python3 checker.py examples/policy.txt examples/mixed.txt --splitter spacy
python3 -m unittest -v
```

The first command defaults to `--splitter rules` and needs only Python.
The second uses a separately installed [spaCy English pipeline](https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0).
Pin the optional dependencies and document their installation. If the model
is missing, explain how to install it and exit without silently changing modes.

## 2. Split claims and preserve their source

Apply the chosen preprocessing mode to both the policy and the answer.

| Mode | Splitting | Morphology |
| --- | --- | --- |
| `rules` | Split on sentence boundaries, line breaks and clear independent clauses. Keep ambiguous conjunctions intact. | Use a small, explicit table of common inflections. |
| `spacy` | Use the dependency tree to distinguish coordinated predicates from lists of objects. | Use part-of-speech tags and lemmas from `en_core_web_sm`. |

For example, “Customers can return products and request refunds” contains
two actions. The spaCy mode can carry “Customers can” into the second claim
for comparison. “Customers must bring a receipt and identification” contains
one requirement with two objects. Keep it together in both modes.

Keep conditions, exceptions and negations attached to their scope. Leave a
sentence intact if splitting could change which action a condition applies to.
Capture character offsets before normalization. Keep any inferred subject in
the comparison text only. Every displayed quote must be an exact source slice.

## 3. Share one matching and verification pipeline

1. **Normalize** both modes into the same ordered comparison tokens. Handle
   case, whitespace, contractions, decimal prices and unambiguous duration
   units. Use a short list of equivalent phrases such as “free of charge” and
   “free”. Preserve words like “only”, “unless”, “may” and “must”.
2. **Rank evidence** by comparing each claim with every policy statement
   using Python's `difflib.SequenceMatcher`. Break ties in document order.
   Fuzzy similarity determines inspection order and cannot establish support.
3. **Verify** the complete normalized claim against each candidate. Check
   the actor, action, value, unit and conditions where the wording allows.
   A different price for the same pass can be a contradiction. A price for
   another pass is insufficient evidence. Avoid pooling numbers across
   unrelated sentences.
4. **Explain** the verdict with a stable reason code, a short human-readable
   reason and the relevant source quote. Use `null` when there is no evidence.

Both modes use the same verdict rules and output schema. The spaCy parser is
a trained local model. Its analysis can change the claims the rules receive.

## 4. Report grounding and omissions separately

| Claim verdict | Decision | Example reason code |
| --- | --- | --- |
| `supported` | A complete normalized policy statement matches. | `SUPPORTED_MATCH` |
| `contradicted` | The same policy fact has a conflicting quantity or opposite polarity. | `NUMERIC_MISMATCH`, `NEGATION_CONFLICT` |
| `not_supported` | Evidence is insufficient, or the claim drops a necessary condition. | `INSUFFICIENT_EVIDENCE`, `MISSING_CONDITION` |
| `not_checkable` | The text is a greeting, courtesy or question. | `NON_CLAIM` |

Return one JSON object with `overall`, `claims` and `missing_required`.
Each claim uses zero-based character offsets with an exclusive end. Claim
offsets refer to the answer and evidence offsets refer to the policy.

```json
{
  "text": "A day pass costs $18.",
  "span": [0, 21],
  "verdict": "contradicted",
  "reason_code": "NUMERIC_MISMATCH",
  "reason": "The answer says $18 and the policy says $12.",
  "evidence": {
    "text": "A day pass costs $12.",
    "span": [0, 21]
  }
}
```

Ignore `not_checkable` claims when summarizing. Any direct contradiction
takes precedence. A mix of supported and unsupported claims gives
`partially_supported`. Otherwise use the common verdict, or `not_checkable`
if there are no factual claims.

Let the policy author prefix a required statement with `[required]`. Report
each marked fact lacking a supported match in `missing_required`. An accurate
answer can still be incomplete.

## 5. Test the behavior

- Run the six bike rental examples covering support, unsupported additions,
  mixed claims, contradictions, off-topic text and a missing required fact.
- Change just one detail at a time. Flip a negation, change a price, swap a
  plan name or drop an exception. Also change the policy while holding the
  answer fixed to confirm that the verdict follows the evidence.
- Check that `$3.50` and `$3.5` agree, a list stays intact, empty input never
  creates support, and every quote equals its source slice.
- Run shared cases through both modes and add a coordinated-verb example
  where the spaCy split should help. Keep model-dependent tests separate so
  the standard-library suite runs offline. Report any skipped model tests.

## 6. Budget and submission

| Minutes | Deliverable |
| --- | --- |
| 0–5 | CLI contract and example files |
| 5–25 | Rules mode, matching and verification |
| 25–35 | Evidence offsets, summary and required facts |
| 35–45 | Optional spaCy preprocessing using the same checker |
| 45–55 | Example suite and contrastive tests |
| 55–60 | README, clean-run check and review of files for public GitHub submission |

Protect the runnable rules mode, tests and documentation if time runs short.
Record any unverified functionality in the README. Publish only original
project files, with no credentials, private notes or employer code.

The main limitation is paraphrase coverage. A valid restatement can receive
`not_supported` when its wording differs substantially. A next experiment
would compare a local natural language inference model with these rules on
the same examples. Leave a separate LLM judge and hybrid retrieval with
BM25, embeddings and reciprocal rank fusion for future work on larger policies.
