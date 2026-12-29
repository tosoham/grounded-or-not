"""Two English preprocessing modes with one representation for comparison."""

import re
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from typing import Iterator


@dataclass(frozen=True)
class Span:
    text: str
    start: int

    def quote(self) -> dict:
        return {"text": self.text, "span": [self.start, self.start + len(self.text)]}


@dataclass(frozen=True)
class Statement:
    source: Span
    key: str  # Comparison text only. An empty key marks a non-claim.
    required: bool = False


@lru_cache(maxsize=1)
def load_spacy():
    try:
        import spacy
        return spacy.load("en_core_web_sm", disable=["ner"])
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "The spaCy splitter needs spaCy and en_core_web_sm. "
            "Run 'python3 -m pip install -r requirements-spacy.txt' or use --splitter rules."
        ) from exc


# A full stop has to end a word so that $3.50 stays together.
SENTENCE = re.compile(r"\S.*?(?:[.!?;](?=\s|$)|(?=[\r\n]|$))")
JOIN = re.compile(r",?\s+(?:and|but)\s+", re.I)
CONDITION = re.compile(r"\b(?:if|unless|except|only|when|provided|before|after|within|until)\b", re.I)
# Require a subject before a common finite verb on each side of a conjunction.
CLAUSE = re.compile(
    r"\S+\s+(?:is|are|will|can|cannot|can't|must|may|has|have|costs?|takes?|"
    r"offers?|delivers?|requires?|accepts?|includes?|lasts?|covers?|ships?)\b", re.I
)
COURTESIES = {"hi", "hello", "thanks", "thank you", "thanks for reaching out", "hope this helps"}


def dependency_prefix(doc, boundary: int) -> str | None:
    """Copy a shared subject and modal only between coordinated actions."""
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    verb = next((t for t in doc if t.idx == boundary), None)
    if root is None or verb is None or verb.dep_ != "conj" or verb.head != root:
        return None
    if verb.pos_ != "VERB" or root.pos_ != "VERB":
        return None
    if any(t.dep_ in {"neg", "advcl"} for t in doc):
        return None
    subject = next((t for t in root.children if t.dep_ == "nsubj"), None)
    if subject is None:
        return None
    # Limit reconstruction to simple subjects, e.g. "Customers can [return ... and] request ...".
    prefix = doc[:root.i]
    if subject.i < root.i and all(
        t in subject.subtree or t.lower_ in {"can", "may", "must", "will"} for t in prefix
    ):
        return prefix.text_with_ws
    return None


def clauses(sentence: str, nlp) -> Iterator[tuple[int, str, str]]:
    """Yield relative offset, literal source and any inherited comparison prefix."""
    joins = list(JOIN.finditer(sentence))
    if joins and not sentence.endswith("?"):
        parts = JOIN.split(sentence)
        # A trailing deadline on a complete first clause stays with that clause.
        # A leading "If ..." or a shared trailing condition may govern both.
        condition = CONDITION.search(sentence)
        local_deadline = (
            condition and condition.group().lower() == "within"
            and joins[0].group().startswith(",")
            and CLAUSE.search(sentence[:condition.start()])
            and not CONDITION.search(sentence[joins[0].end():])
        )
        if (not condition or local_deadline) and all(CLAUSE.search(part) for part in parts):
            for start, part in zip([0] + [j.end() for j in joins], parts):
                yield start, part, ""
            return
        if nlp and len(joins) == 1 and not condition:
            start = joins[0].end()
            prefix = dependency_prefix(nlp(sentence), start)
            if prefix:
                yield 0, parts[0], ""
                yield start, parts[1], prefix
                return
    yield 0, sentence, ""


INFLECTIONS = {
    "costs": "cost", "takes": "take", "offers": "offer", "delivers": "deliver",
    "requires": "require", "includes": "include", "accepts": "accept",
    "days": "day", "hours": "hour", "weeks": "week", "minutes": "minute",
    "customers": "customer", "items": "item", "products": "product", "bikes": "bike",
}
SMALL = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
         "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
NUMBER_WORDS = dict(zip(SMALL + TENS, [*range(20), *range(20, 100, 10)]))
NUMBER_WORDS.update({
    f"{ten} {one}": NUMBER_WORDS[ten] + NUMBER_WORDS[one]
    for ten in TENS for one in SMALL[1:10]
})
DURATION = re.compile(
    rf"\b(\d+(?:\.\d+)?|(?:{'|'.join(TENS)})(?: - | )[a-z]+|[a-z]+) "
    r"(minute|hour|day|week)\b"
)
RANGE = re.compile(r"\d (?:-|–|—|to|and) \d")
PRICE = re.compile(r"([$£€])\s*(\d+\.\d+)\b")


def duration(match: re.Match) -> str:
    """Use minutes for fixed durations. Leave business days alone."""
    value, unit = match.groups()
    value = value.replace(" - ", " ")
    if (value[0].isalpha() and value not in NUMBER_WORDS) or len(value) > 18:
        return match.group()
    minutes = Decimal(NUMBER_WORDS.get(value, value)) * {
        "minute": 1, "hour": 60, "day": 1440, "week": 10080
    }[unit]
    return f"{minutes.normalize():f} minute"


def normalize(text: str, nlp=None) -> str:
    text = " ".join(text.replace("’", "'").split()).rstrip(".!?;")
    text = re.sub(r"\b(?:cannot|can't)\b", "can not", text, flags=re.I)
    text = re.sub(r"\bwon't\b", "will not", text, flags=re.I)
    text = re.sub(r"\b(is|are|must|do|does|did|should)n't\b", r"\1 not", text, flags=re.I)
    text = re.sub(r"\b(?:is|are) required to\b", "must", text, flags=re.I)
    text = re.sub(r"\b(?:is|are) (not )?allowed to\s+", r"can \1", text, flags=re.I)
    text = re.sub(r"\b(?:free of charge|at no cost)\b", "free", text, flags=re.I)
    if nlp:
        # Keep punctuation, function words and spacing for the shared tokenizer.
        text = "".join(
            (t.lemma_ if t.pos_ in {"NOUN", "VERB"} else t.text) + t.whitespace_
            for t in nlp(text)
        )
    # Limit decimal cleanup to prices. A plan called 2.10 can differ from 2.1.
    text = PRICE.sub(lambda m: m[1] + m[2].rstrip("0").rstrip("."), text)
    tokens = re.findall(r"\d+\.\d+|\w+|[^\w\s]", text.casefold())
    key = " ".join(INFLECTIONS.get(t, t) for t in tokens)
    # Converting just the last endpoint would make 5–7 days match 5–168 hours.
    return key if RANGE.search(key) else DURATION.sub(duration, key)


def statements(text: str, nlp=None, *, policy=False) -> Iterator[Statement]:
    for match in SENTENCE.finditer(text):
        raw = match.group().rstrip()
        required = policy and raw.startswith("[required]")
        sentence = raw.removeprefix("[required]").lstrip() if required else raw
        start = match.start() + len(raw) - len(sentence)
        if not re.search(r"\w", sentence):
            continue
        for offset, part, prefix in clauses(sentence, nlp):
            key = normalize(prefix + part, nlp)
            if part.endswith("?") or key in COURTESIES:
                key = ""
            yield Statement(Span(part, start + offset), key, required)
