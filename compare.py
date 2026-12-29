"""Run a small, paired comparison of the two preprocessing modes."""

import argparse
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

from checker import check
from preprocessing import load_spacy


class Case(NamedTuple):
    name: str
    policy: str
    answer: str
    expected: list[tuple[str, str]]  # Verbatim claim text and expected verdict.


def single(name, policy, answer, verdict):
    return Case(name, policy, answer, [(answer, verdict)])


# Fixed labels, independent of both splitters. Include examples where splitting
# would change the meaning, as well as examples where a second claim is hidden.
CASES = [
    single("Price formatting", "A pass costs $12.", "A pass costs $12.00.", "supported"),
    single("Changed price", "A pass costs $12.", "A pass costs $18.", "contradicted"),
    single("Negation", "You cannot park here.", "You can park here.", "contradicted"),
    single("Changed plan", "Gold includes breakfast.", "Silver includes breakfast.", "not_supported"),
    Case("Two subjects", "A lock is free.", "A lock is free, and delivery is free.",
         [("A lock is free", "supported"), ("delivery is free.", "not_supported")]),
    Case("Two allowed actions", "Customers can reserve a bike. Customers can pay online.",
         "Customers can reserve a bike and pay online.",
         [("Customers can reserve a bike", "supported"), ("pay online.", "supported")]),
    Case("Invented second action", "You can rent a bike.",
         "You can rent a bike and borrow a tent.",
         [("You can rent a bike", "supported"), ("borrow a tent.", "not_supported")]),
    Case("Prohibited second action", "Members can use the gym. Members cannot bring guests.",
         "Members can use the gym and bring guests.",
         [("Members can use the gym", "supported"), ("bring guests.", "contradicted")]),
    single("List of objects", "You must bring ID and proof of address.",
           "You must bring ID and proof of address.", "supported"),
    single("Shared condition", "You can enter and swim if a lifeguard is present.",
           "You can enter and swim if a lifeguard is present.", "supported"),
    single("Dropped condition", "You can cancel only if the trail closes.",
           "You can cancel.", "not_supported"),
    single("Noun inflection", "We accept payment by card.",
           "We accept payments by card.", "supported"),
    single("Tense changes meaning", "We send a receipt.",
           "We sent a receipt.", "not_supported"),
    single("Changed allowance", "The limit is one guest.",
           "The limit is two guests.", "contradicted"),
    single("Paraphrase", "Helmet rental is free.",
           "There is no charge for renting a helmet.", "supported"),
    single("Exception in next sentence", "Helmet rental is free. This applies only on weekdays.",
           "Helmet rental is free.", "not_supported"),
]


def evaluate(case, mode):
    """A correct split needs the right boundaries, even if the overall verdict agrees."""
    claims = check(case.policy, case.answer, mode)["claims"]
    if len(claims) != len(case.expected):
        return "split error"
    offset = 0
    for claim, (text, _) in zip(claims, case.expected):
        start = case.answer.index(text, offset)
        offset = start + len(text)
        if claim["text"] != text or claim["span"] != [start, offset]:
            return "split error"
    errors = [c for c, (_, label) in zip(claims, case.expected) if c["verdict"] != label]
    if any(c["verdict"] == "supported" for c in errors):
        return "false support"
    return "verdict error" if errors else "correct"


def report(results):
    lines = [
        "| Mode | Correct splits | Correct splits and verdicts | False support after correct split |",
        "| --- | ---: | ---: | ---: |",
    ]
    for mode, outcomes in results.items():
        splits = len(outcomes) - outcomes.count("split error")
        correct = outcomes.count("correct")
        false_support = outcomes.count("false support")
        lines.append(f"| {mode} | {splits}/{len(outcomes)} | {correct}/{len(outcomes)} | {false_support} |")
    if "spaCy" in results:
        delta = results["spaCy"].count("correct") - results["Rules"].count("correct")
        if delta:
            difference = "more" if delta > 0 else "fewer"
            lines.extend(["", f"spaCy passed {abs(delta)} {difference} of these cases than rules."])
        else:
            lines.extend(["", "Both modes passed the same number of cases."])
        for mode, other in [("spaCy", "Rules"), ("Rules", "spaCy")]:
            wins = [case.name for case, here, there in zip(CASES, results[mode], results[other])
                    if here == "correct" and there != "correct"]
            if wins:
                lines.extend(["", f"{mode} alone passed {', '.join(wins)}."])
        lines.extend(["", f"Tested with spaCy {version('spacy')} and en_core_web_sm {version('en_core_web_sm')}."])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules-only", action="store_true", help="run without optional dependencies")
    parser.add_argument("--update-readme", action="store_true", help="save a completed two-mode comparison")
    args = parser.parse_args()
    if args.rules_only and args.update_readme:
        parser.error("Updating the comparison requires both modes.")
    results = {"Rules": [evaluate(case, "rules") for case in CASES]}
    if not args.rules_only:
        try:
            load_spacy()
        except RuntimeError:
            parser.error("Install requirements-spacy.txt for both modes or use --rules-only for the baseline.")
        results["spaCy"] = [evaluate(case, "spacy") for case in CASES]

    for i, case in enumerate(CASES):
        print(f"{case.name:<30}", "   ".join(f"{m}: {scores[i]}" for m, scores in results.items()))
    summary = report(results)
    print("\n" + summary)
    if args.update_readme:
        path = Path(__file__).resolve().with_name("README.md")
        before, start, rest = path.read_text(encoding="utf-8").partition("<!-- comparison:start -->")
        _, end, after = rest.partition("<!-- comparison:end -->")
        if not start or not end:
            parser.error("Comparison markers missing from README.md")
        path.write_text(before + start + "\n\n" + summary + "\n\n" + end + after, encoding="utf-8")


if __name__ == "__main__":
    main()
