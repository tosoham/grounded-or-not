"""Check an AI answer against a short English policy and print JSON."""

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from preprocessing import CONDITION, Statement, load_spacy, statements


# A conflicting quantity needs a unit and the same surrounding policy wording.
QUANTITY = re.compile(r"([$£€] )?\b(\d+(?:\.\d+)?)\b( (?:minute\b|business day\b|%))?")
NEGATION = re.compile(r"\b(is|are|can|must|will) not\b|\b(?:do|does) not ")
NON_EXACT = re.compile(r"\b(?:not|up to|at least|at most|over|under|more than|less than|about)\b")


def quantity_conflict(claim: str, fact: str) -> str | None:
    """Only compare one amount with identical context, including currency or unit."""
    if NON_EXACT.search(claim):
        return None
    left, right = list(QUANTITY.finditer(claim)), list(QUANTITY.finditer(fact))
    if len(left) != 1 or len(right) != 1:
        return None
    a, b = left[0], right[0]
    if not (a[1] or a[3]) or claim[:a.start(2)] != fact[:b.start(2)]:
        return None
    if claim[a.end(2):] != fact[b.end(2):]:
        return None
    if a[1]:
        return f"The answer says {a[0].replace(' ', '')} and the policy says {b[0].replace(' ', '')}."
    if a[3] == " %":
        return f"The answer says {a[2]}% and the policy says {b[2]}%."
    return "The answer gives a different duration for the same policy statement."


def drops_condition(claim: str, fact: str) -> bool:
    condition = CONDITION.search(fact)
    if not condition:
        return False
    if condition.start() == 0:  # "If the trail is closed, you can cancel."
        return fact.partition(" , ")[2] == claim
    main = fact[:condition.start()].rstrip().removesuffix(" but")
    return main.rstrip(" ,") == claim


def verify(claim: Statement, facts: list[Statement]) -> dict:
    def result(verdict, code, reason, fact=None):
        return {
            **claim.source.quote(),
            "verdict": verdict,
            "reason_code": code,
            "reason": reason,
            "evidence": fact.source.quote() if fact else None,
        }

    key = claim.key
    if not key:
        return result("not_checkable", "NON_CLAIM", "Question or courtesy.")

    # Sorting is stable, so equally similar candidates stay in policy order.
    # No similarity score or threshold is allowed to establish support.
    def similarity(fact):
        return SequenceMatcher(None, key, fact.key, autojunk=False).ratio()

    conditional = None
    for fact in sorted(facts, key=similarity, reverse=True):
        reference = fact.key
        if key == reference:
            return result("supported", "SUPPORTED_MATCH",
                          "The complete normalized statement matches the policy.", fact)
        if NEGATION.sub(r"\1", key, count=1) == reference or NEGATION.sub(r"\1", reference, count=1) == key:
            return result("contradicted", "NEGATION_CONFLICT",
                          "The policy states the opposite for the same action.", fact)
        mismatch = quantity_conflict(key, reference)
        if mismatch:
            return result("contradicted", "NUMERIC_MISMATCH", mismatch, fact)
        if conditional is None and drops_condition(key, reference):
            conditional = fact

    if conditional:
        return result("not_supported", "MISSING_CONDITION",
                      "The answer omits a condition in the policy.", conditional)
    return result("not_supported", "INSUFFICIENT_EVIDENCE",
                  "No complete policy statement establishes this claim.")


def summarize(verdicts: set[str]) -> str:
    verdicts = verdicts - {"not_checkable"}
    if not verdicts:
        return "not_checkable"
    if "contradicted" in verdicts:
        return "contradicted"
    if len(verdicts) > 1:
        return "partially_supported"
    return next(iter(verdicts))


def check(reference: str, answer: str, splitter: str = "rules") -> dict:
    """Check the answer. Missing required facts are independent of grounding."""
    if splitter not in {"rules", "spacy"}:
        raise ValueError("splitter must be 'rules' or 'spacy'")
    nlp = load_spacy() if splitter == "spacy" else None
    facts = [f for f in statements(reference, nlp, policy=True) if f.key]
    claims = []
    covered = set()
    for claim in statements(answer, nlp):
        report = verify(claim, facts)
        claims.append(report)
        if report["verdict"] == "supported":
            covered.add(claim.key)
    return {
        "overall": summarize({c["verdict"] for c in claims}),
        "claims": claims,
        "missing_required": [
            f.source.quote() for f in facts if f.required and f.key not in covered
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="UTF-8 policy file")
    parser.add_argument("answer", type=Path, help="UTF-8 answer file")
    parser.add_argument("--splitter", choices=["rules", "spacy"], default="rules",
                        help="preprocessing mode (default: rules)")
    args = parser.parse_args()
    try:
        # Keep CRLF intact so offsets point into the original input.
        reference = args.reference.read_bytes().decode("utf-8")
        answer = args.answer.read_bytes().decode("utf-8")
        result = check(reference, answer, args.splitter)
    except (OSError, UnicodeError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
