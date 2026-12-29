# Grounded or not

Check an AI answer against a short English policy. Each claim gets a verdict,
a reason, and a quote from the policy when there is relevant evidence.

## Quick start

From this directory, run the mixed example with Python 3.10 or later.
The default mode uses only the standard library and works offline.

```sh
python3 checker.py examples/policy.txt examples/mixed.txt
```

The result is `partially_supported`. The policy confirms the photo ID
requirement and free helmet rental. The answer also promises hotel delivery,
which the policy never mentions.

| Try another answer from `examples/` | Expected result | What to look for |
| --- | --- | --- |
| `supported.txt` | `supported` | $12.00 matches $12. The greeting is ignored in the summary. |
| `unsupported.txt` | `not_supported` | Hotel delivery has no evidence. |
| `contradiction.txt` | `contradicted` | The price changes and a restriction on trains is reversed. |
| `off_topic.txt` | `not_supported` | Only the supplied policy counts as evidence. |
| `omission.txt` | `supported` | The answer is accurate but omits the required photo ID fact. |

For your own inputs, pass the paths to two UTF-8 text files or call the function directly.

```python
from checker import check

result = check("A day pass costs $12.", "A day pass costs $18.")
print(result["claims"][0])
```

The CLI writes one JSON object to standard output. Here is the claim from
that example.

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

Offsets count characters from zero. The end is exclusive, so
`answer[start:end]` reproduces the claim. Evidence and missing facts use
offsets into the original policy. Missing evidence appears as `null`.

## How decisions work

1. Split both texts into sentences and simple independent clauses. Keep
   conditions and ambiguous lists together. Retain the original text for quotes.
2. Normalize comparison text. Expand common contractions, map a short list of
   inflections and phrases, and compare prices and fixed durations in common
   units. Two days can match 48 hours. Two business days stay distinct.
3. Rank all policy statements for each claim with `difflib.SequenceMatcher`.
   Ties preserve document order. A high similarity score alone cannot prove a claim.
4. Require a complete normalized match for `supported`. An opposite negation
   or a changed quantity with the same surrounding wording can give
   `contradicted`. A dropped condition or insufficient evidence gives
   `not_supported`. Questions and common greetings are `not_checkable`.

A contradiction takes precedence in `overall`. A mix of supported and
unsupported claims gives `partially_supported`. An empty answer or one with
no checkable claims gives `not_checkable`. The CLI exits successfully for
all verdicts. Invalid arguments, unreadable inputs and unavailable modes
give an error on standard error and exit code 2.

## Required facts

Prefix a policy sentence with `[required]` to make it mandatory. For example,
the sample policy says `[required] You must show a photo ID at pickup.`

```sh
python3 checker.py examples/policy.txt examples/omission.txt
```

The answer correctly explains the train restriction, so `overall` is
`supported`. It leaves out the ID requirement, so `missing_required` contains
that policy quote and its character offsets. Adding the ID instruction clears
the flag. Unmarked policy facts are optional.

## Optional spaCy mode

The rules mode uses limited English morphology. For dependency parsing
and noun and verb lemmatization, install the pinned packages in a separate
environment. Use Python 3.12 for these commands. Installation needs network
access, after which checking runs locally.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-spacy.txt
.venv/bin/python checker.py examples/policy.txt examples/mixed.txt --splitter spacy
.venv/bin/python -m unittest -v
```

The [English pipeline](https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0)
can identify a shared subject in “Customers can reserve a bike and pay online.”
The splitter can then compare “pay online” with “Customers can pay online”
while citing the literal source. Both modes use the same ranking, verdict
rules and JSON format. Requesting spaCy without the model gives an installation
hint and never silently switches modes.

## Does spaCy improve the checker?

I would keep rules as the default for a short policy. They run offline without
any setup. The most promising use of spaCy here is finding a second action
that shares a subject with the first.

I tested “Customers can return products and request refunds” against two
separate policy statements allowing those actions. Rules kept the sentence
together and returned `not_supported`. With a hand-annotated spaCy dependency
tree, the splitter recovered both claims and the same verifier supported
each one. That isolates the benefit of a **correct parse**. How often the
trained parser produces one is a separate question.

The [comparison script](compare.py) has 16 hand-labeled cases. They include
shared subjects, lists that should stay intact, changes in tense, and missing
exceptions. Each mode receives the same policy and answer. A split passes
only if every claim has the expected text and character offsets in order.
The full case also requires every verdict to match. The last column counts
correctly split cases where the checker accepted at least one wrong claim.

<!-- comparison:start -->

| Mode | Correct splits | Correct splits and verdicts | False support after correct split |
| --- | ---: | ---: | ---: |
| Rules | 13/16 | 9/16 | 1 |
| spaCy | 16/16 | 12/16 | 2 |

spaCy passed 3 more of these cases than rules.

spaCy alone passed Two allowed actions, Invented second action, Prohibited second action, Noun inflection.

Rules alone passed Tense changes meaning.

Tested with spaCy 3.8.14 and en_core_web_sm 3.8.0.

<!-- comparison:end -->

These are targeted checks, not an estimate of accuracy on customer traffic.
Look for improvements on shared actions and regressions such as treating
“We send a receipt” as evidence that “We sent a receipt.”

Run the baseline with `python3 compare.py --rules-only`. After the optional
installation above, run both modes and print the result for every case.

```sh
.venv/bin/python compare.py
```

Add `--update-readme` to replace the results above with the measured
comparison and installed versions. A missing model stops the comparison
and leaves the recorded results intact.

## Tests

```sh
python3 -m unittest -v
```

Tests cover all six examples, changes to both the answer and policy, exact
source slices, CLI input handling, and the two preprocessing paths. Optional
tests report a skip when their dependencies are absent. The hand-annotated
dependency test and the live English model test run separately.

## Where the checker gets it wrong

- **Missed paraphrase.** The sample policy says “Helmet rental is free.”
  The rules mark “There is no charge for renting a helmet” as `not_supported`
  because the wording falls outside the synonym list.
- **Missed exception.** Add “This offer applies only on weekdays” as the next
  policy sentence. The checker still accepts “Helmet rental is free” on its
  own because it checks each policy statement in isolation.

The first improvement I would test is a local entailment model on paraphrases
paired with nearly identical false claims. I would measure its effect on
both missed support and false support before changing the verdict rules.
See [the design plan](plan.md) for the scope and longer-term options.
