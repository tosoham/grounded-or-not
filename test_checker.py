"""Behavioral tests for the public API and CLI."""

import json
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from checker import check
from compare import CASES as COMPARISON_CASES, evaluate
from preprocessing import clauses

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"
POLICY = (EXAMPLES / "policy.txt").read_text(encoding="utf-8")
# Case -> (overall verdict, individual verdicts, number of missing required facts)
CASES = {
    "supported": ("supported", ["not_checkable", "supported", "supported"], 0),
    "unsupported": ("not_supported", ["not_supported"], 1),
    "mixed": ("partially_supported", ["supported", "supported", "not_supported"], 0),
    "contradiction": ("contradicted", ["contradicted", "contradicted"], 1),
    "off_topic": ("not_supported", ["not_supported"], 1),
    "omission": ("supported", ["supported"], 1),
}


class Examples(unittest.TestCase):
    def assert_quote(self, source, quote):
        start, end = quote["span"]
        self.assertTrue(0 <= start < end <= len(source))
        self.assertEqual(source[start:end], quote["text"])

    def run_examples(self, splitter):
        for name, (overall, verdicts, missing) in CASES.items():
            with self.subTest(name=name, splitter=splitter):
                answer = (EXAMPLES / f"{name}.txt").read_text(encoding="utf-8")
                report = check(POLICY, answer, splitter)
                self.assertEqual(report["overall"], overall)
                self.assertEqual([c["verdict"] for c in report["claims"]], verdicts)
                self.assertEqual(len(report["missing_required"]), missing)
                for claim in report["claims"]:
                    self.assert_quote(answer, claim)
                    self.assertTrue(claim["reason_code"] and claim["reason"])
                    if claim["evidence"]:
                        self.assert_quote(POLICY, claim["evidence"])
                for fact in report["missing_required"]:
                    self.assert_quote(POLICY, fact)
                    self.assertEqual(fact["text"], "You must show a photo ID at pickup.")

    def test_rules(self):
        self.run_examples("rules")

    def test_adding_required_fact_clears_omission(self):
        answer = (EXAMPLES / "omission.txt").read_text(encoding="utf-8")
        incomplete = check(POLICY, answer)
        complete = check(POLICY, answer + "\nYou must show a photo ID at pickup.")
        self.assertEqual(incomplete["overall"], "supported")
        self.assertEqual(complete["overall"], "supported")
        self.assertEqual(len(incomplete["missing_required"]), 1)
        self.assertEqual(complete["missing_required"], [])

    def test_conflicts_have_evidence_and_off_topic_claims_do_not(self):
        answer = (EXAMPLES / "contradiction.txt").read_text(encoding="utf-8")
        price, train = check(POLICY, answer)["claims"]
        self.assertEqual(price["reason_code"], "NUMERIC_MISMATCH")
        self.assertEqual(price["evidence"]["text"], "A day pass costs $12.")
        self.assertEqual(train["reason_code"], "NEGATION_CONFLICT")
        self.assertEqual(train["evidence"]["text"], "You cannot take rental bikes on trains.")

        unrelated = (EXAMPLES / "off_topic.txt").read_text(encoding="utf-8")
        claim = check(POLICY, unrelated)["claims"][0]
        self.assertEqual(claim["reason_code"], "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(claim["evidence"])

    @unittest.skipUnless(find_spec("en_core_web_sm"), "optional spaCy English model missing")
    def test_spacy(self):
        self.run_examples("spacy")
        policy = "Customers can reserve a bike. Customers can pay online."
        answer = "Customers can reserve a bike and pay online."
        result = check(policy, answer, "spacy")
        self.assertEqual(result["overall"], "supported")
        self.assertEqual(len(result["claims"]), 2)
        self.assert_quote(answer, result["claims"][1])
        self.assertEqual(result["claims"][1]["text"], "pay online.")


class Verification(unittest.TestCase):
    def test_change_one_detail(self):
        for policy, answer, code in [
            ("A pass costs $3.50.", "A pass costs $3.5.", "SUPPORTED_MATCH"),
            ("A pass costs $3.50.", "A pass costs $3.55.", "NUMERIC_MISMATCH"),
            ("A pass costs $3.50.", "A pass costs €3.50.", "INSUFFICIENT_EVIDENCE"),
            ("It is not $10.", "It is not $5.", "INSUFFICIENT_EVIDENCE"),
            ("It costs up to $5.", "It costs up to $10.", "INSUFFICIENT_EVIDENCE"),
            ("Returns are free.", "Returns are free of charge.", "SUPPORTED_MATCH"),
            ("Returns are free.", "Returns aren't free.", "NEGATION_CONFLICT"),
            ("We accept returns.", "We don't accept returns.", "NEGATION_CONFLICT"),
            ("Returns are free, but only for members.", "Returns are free.", "MISSING_CONDITION"),
            ("You can't swim.", "You are not allowed to swim.", "SUPPORTED_MATCH"),
            ("You may cancel.", "You must cancel.", "INSUFFICIENT_EVIDENCE"),
            ("It takes 2 days.", "It takes 48 hours.", "SUPPORTED_MATCH"),
            ("It takes 1.5 days.", "It takes 36 hours.", "SUPPORTED_MATCH"),
            ("It takes thirty days.", "It takes 30 days.", "SUPPORTED_MATCH"),
            ("It takes twenty-four hours.", "It takes 1 day.", "SUPPORTED_MATCH"),
            ("It takes 5–7 days.", "It takes 5–168 hours.", "INSUFFICIENT_EVIDENCE"),
            ("It takes 2 business days.", "It takes 2 days.", "INSUFFICIENT_EVIDENCE"),
            ("It takes 2 days.", "It takes 3 days.", "NUMERIC_MISMATCH"),
            ("You can cancel if the park closes.", "You can cancel.", "MISSING_CONDITION"),
            ("Unless it rains, we deliver.", "We deliver.", "MISSING_CONDITION"),
            ("You can cancel.", "You can cancel if it rains.", "INSUFFICIENT_EVIDENCE"),
            ("Plan 3 is free.", "Plan 4 is free.", "INSUFFICIENT_EVIDENCE"),
            ("Plan 2.10 is free.", "Plan 2.1 is free.", "INSUFFICIENT_EVIDENCE"),
        ]:
            with self.subTest(policy=policy, answer=answer):
                claim = check(policy, answer)["claims"][0]
                self.assertEqual(claim["reason_code"], code)
                if code == "INSUFFICIENT_EVIDENCE":
                    self.assertIsNone(claim["evidence"])
                else:
                    self.assertEqual(claim["evidence"]["text"], policy)

    def test_reference_edits_change_verdict(self):
        answer = "A day pass costs $18."
        for policy, expected in [
            ("A week pass costs $18.", "not_supported"),
            ("A week pass costs $18. A day pass costs $12.", "contradicted"),
            ("A week pass costs $12. A day pass costs $18.", "supported"),
        ]:
            self.assertEqual(check(policy, answer)["overall"], expected)

    def test_fuzzy_similarity_cannot_prove_support(self):
        policy = "Premium members can return products for a refund within 30 days."
        answer = policy.replace("Premium", "PremiumPlus")
        self.assertEqual(check(policy, answer)["overall"], "not_supported")

    def test_order_stable_evidence_and_contradiction_precedence(self):
        result = check("It is free. IT IS FREE.", "It is free. It is not free. It is green.")
        self.assertEqual(result["overall"], "contradicted")
        self.assertEqual(result["claims"][0]["evidence"]["span"], [0, 11])

    def test_lists_and_shared_conditions_stay_together(self):
        for sentence in [
            "You must bring a receipt and identification.",
            "You may take bags, hats, and shoes.",
            "If it rains, we deliver and you can cancel.",
            "You can rent if you show ID and your account is active.",
        ]:
            self.assertEqual(len(check("", sentence)["claims"]), 1)
        self.assertEqual(check("You may take bags, hats, and shoes.", "Shoes.")["overall"],
                         "not_supported")

    def test_deadline_stays_attached_to_the_first_claim(self):
        policy = "You can return items within 30 days."
        report = check(policy, "You can return items within 30 days, and shipping is free.")
        self.assertEqual(report["overall"], "partially_supported")
        self.assertEqual(report["claims"][0]["text"], policy.rstrip("."))
        self.assertEqual(report["claims"][1]["text"], "shipping is free.")

    def test_only_supported_claims_cover_requirements(self):
        report = check("[required] Socks are free and hats are free.", "Hats aren't free. Socks are free.")
        self.assertEqual(report["overall"], "contradicted")
        self.assertEqual([f["text"] for f in report["missing_required"]], ["hats are free."])

    def test_empty_inputs_and_non_claims(self):
        self.assertEqual(check("", "Nothing is free.")["overall"], "not_supported")
        self.assertEqual(check(POLICY, "")["claims"], [])
        self.assertEqual(len(check(POLICY, "")["missing_required"]), 1)
        self.assertEqual(check(POLICY, "Thanks! Is it free?")["overall"], "not_checkable")
        self.assertEqual(check("Is it free?", "Is it free.")["overall"], "not_supported")

    @unittest.skipUnless(find_spec("spacy"), "optional spaCy package missing")
    def test_hand_annotated_dependency_tree(self):
        import spacy
        from spacy.tokens import Doc

        parsed = Doc(
            spacy.blank("en").vocab,
            words="Customers can return products and request refunds .".split(),
            spaces=[True] * 6 + [False, False],
            heads=[2, 2, 2, 2, 2, 2, 5, 2],
            deps="nsubj aux ROOT dobj cc conj dobj punct".split(),
            pos="NOUN AUX VERB NOUN CCONJ VERB NOUN PUNCT".split(),
        )
        # Hold the verifier fixed and supply the correct parse by hand. This
        # isolates what the splitter can do without scoring the trained model.
        policy = "Customers can return products. Customers can request refunds."
        self.assertEqual(check(policy, parsed.text)["overall"], "not_supported")
        parts = list(clauses(parsed.text, lambda _: parsed))
        self.assertEqual(len(parts), 2)
        for _, literal, prefix in parts:
            self.assertEqual(check(policy, prefix + literal)["overall"], "supported")
        start, literal, prefix = parts[1]
        self.assertEqual(parsed.text[start:], literal)
        self.assertEqual(prefix + literal, "Customers can request refunds.")


class Comparison(unittest.TestCase):
    def test_labels_are_ordered_literal_slices(self):
        self.assertEqual(len({case.name for case in COMPARISON_CASES}), len(COMPARISON_CASES))
        for case in COMPARISON_CASES:
            with self.subTest(case=case.name):
                end = 0
                for text, label in case.expected:
                    self.assertIn(label, {"supported", "not_supported", "contradicted"})
                    end = case.answer.index(text, end) + len(text)

    def test_scoring_distinguishes_boundaries_from_verdicts(self):
        case = COMPARISON_CASES[0]
        self.assertEqual(evaluate(case, "rules"), "correct")
        with patch("compare.check", return_value=check(case.policy, case.answer)) as checker:
            claim = checker.return_value["claims"][0]
            claim["span"][0] += 1
            self.assertEqual(evaluate(case, "rules"), "split error")
            claim["span"][0] -= 1
            claim["verdict"] = "not_supported"
            self.assertEqual(evaluate(case, "rules"), "verdict error")
            claim["verdict"] = "supported"
            negative = case._replace(expected=[(case.answer, "not_supported")])
            self.assertEqual(evaluate(negative, "rules"), "false support")


class CLI(unittest.TestCase):
    def test_invalid_input_reports_error_on_stderr(self):
        with TemporaryDirectory() as directory:
            missing = Path(directory) / "no-policy.txt"
            result = subprocess.run(
                [sys.executable, ROOT / "checker.py", missing, EXAMPLES / "mixed.txt"],
                text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertIn(missing.name, result.stderr)

    def test_utf8_and_crlf_offsets(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "answer.txt"
            text = "Café costs €2.\r\nIt is free."
            path.write_bytes(text.encode("utf-8"))
            command = [sys.executable, ROOT / "checker.py", path, path, "--splitter", "rules"]
            result = subprocess.run(command, capture_output=True, check=True)
            claims = json.loads(result.stdout)["claims"]
            self.assertEqual(claims[1]["span"], [text.index("It"), len(text)])
            self.assertEqual(claims[1]["span"], claims[1]["evidence"]["span"])

    def test_missing_model_is_an_explicit_error(self):
        with patch.dict(sys.modules, {"spacy": None}):
            from preprocessing import load_spacy
            load_spacy.cache_clear()
            with self.assertRaisesRegex(RuntimeError, "requirements-spacy.txt"):
                check("", "", "spacy")


if __name__ == "__main__":
    unittest.main()
