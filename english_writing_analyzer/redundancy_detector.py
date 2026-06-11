"""
Redundancy / Wordiness Detector — New Module (Fix #7)

Detects phrases where words are unnecessarily repeated in meaning:
  • "returned back home" → "returned home"
  • "final outcome" → "outcome"
  • "advance planning" → "planning"
  • "past history" → "history"
  • "basic fundamentals" → "fundamentals"
  • "free gift" → "gift"
  • "end result" → "result"

Also catches:
  • Wordy prepositional phrases (due to the fact that → because)
  • Unnecessary qualifiers on absolute adjectives (very unique → unique)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


# ── Redundant phrases: pattern → (concise form, explanation) ──────────────────
REDUNDANT_PHRASES: Dict[str, Tuple[str, str]] = {
    # Pleonasms (semantically redundant)
    "returned back":        ("returned", '"Back" is implied by "returned".'),
    "returned back home":   ("returned home", '"Back" is implied by "returned".'),
    "revert back":          ("revert", '"Back" is redundant with "revert".'),
    "refer back":           ("refer", '"Back" is redundant with "refer".'),
    "reply back":           ("reply", '"Back" is redundant with "reply".'),
    "repeat again":         ("repeat", '"Again" is redundant with "repeat".'),
    "reiterate again":      ("reiterate", '"Again" is implied by "reiterate".'),
    "recur again":          ("recur", '"Again" is redundant with "recur".'),
    "reappear again":       ("reappear", '"Again" is redundant with "reappear".'),
    "final outcome":        ("outcome", '"Final" is implied by "outcome".'),
    "final conclusion":     ("conclusion", '"Final" is implied by "conclusion".'),
    "final end":            ("end", '"Final" is implied by "end".'),
    "end result":           ("result", '"End" is implied by "result".'),
    "end goal":             ("goal", '"End" is implied by "goal".'),
    "advance planning":     ("planning", '"Planning" is always done in advance.'),
    "advance warning":      ("warning", '"Warnings" are always given in advance.'),
    "advance notice":       ("notice", '"Notice" implies advance.'),
    "past history":         ("history", '"History" is always about the past.'),
    "past experience":      ("experience", '"Experience" is always in the past.'),
    "past memories":        ("memories", '"Memories" are always of the past.'),
    "past record":          ("record", '"Record" implies the past.'),
    "future plans":         ("plans", '"Plans" are always about the future.'),
    "future prospects":     ("prospects", '"Prospects" are always about the future.'),
    "future predictions":   ("predictions", '"Predictions" are always about the future.'),
    "basic fundamentals":   ("fundamentals", '"Fundamentals" are by definition basic.'),
    "basic essentials":     ("essentials", '"Essentials" are by definition basic.'),
    "basic principles":     ("principles", 'Consider just "principles".'),
    "free gift":            ("gift", 'A gift is always free.'),
    "free bonus":           ("bonus", 'A bonus is free by nature.'),
    "added bonus":          ("bonus", '"Added" is redundant with "bonus".'),
    "true facts":           ("facts", 'Facts are by definition true.'),
    "actual facts":         ("facts", '"Actual" is redundant with "facts".'),
    "completely eliminate": ("eliminate", '"Eliminate" means to remove completely.'),
    "completely destroy":   ("destroy", '"Destroy" implies completeness.'),
    "completely finished":  ("finished", '"Completely" is redundant with "finished".'),
    "completely full":      ("full", '"Full" already means completely full.'),
    "absolutely necessary": ("necessary", 'Consider just "necessary".'),
    "absolutely certain":   ("certain", '"Certain" implies absolute certainty.'),
    "close proximity":      ("proximity", '"Proximity" means closeness.'),
    "exact same":           ("same", '"Exact" is redundant with "same".'),
    "exact replica":        ("replica", '"Replica" implies exactness.'),
    "small in size":        ("small", 'Use just "small".'),
    "large in size":        ("large", 'Use just "large".'),
    "red in color":         ("red", 'Use just "red".'),
    "round in shape":       ("round", 'Use just "round".'),
    "twelve in number":     ("twelve", 'Use just "twelve".'),
    "general public":       ("public", '"Public" already implies the general population.'),
    "unexpected surprise":  ("surprise", 'A surprise is always unexpected.'),
    "new innovation":       ("innovation", '"Innovation" implies newness.'),
    "new invention":        ("invention", '"Invention" implies newness.'),
    "new record":           ("record", 'Consider just "record" or specify the comparison.'),
    "mutual cooperation":   ("cooperation", '"Cooperation" is mutual by definition.'),
    "joint collaboration":  ("collaboration", '"Collaboration" is joint by definition.'),
    "fellow colleague":     ("colleague", '"Colleague" implies fellowship.'),
    "fellow peers":         ("peers", '"Peers" implies fellowship.'),
    "sum total":            ("total", '"Total" already means the sum.'),
    "total sum":            ("total", '"Total" already means the sum.'),
    "merge together":       ("merge", '"Merge" implies togetherness.'),
    "combine together":     ("combine", '"Combine" implies togetherness.'),
    "gather together":      ("gather", '"Gather" implies togetherness.'),
    "join together":        ("join", '"Join" implies togetherness.'),
    "connect together":     ("connect", '"Connect" implies togetherness.'),
    "mix together":         ("mix", '"Mix" implies togetherness.'),
    "blend together":       ("blend", '"Blend" implies togetherness.'),
    "share together":       ("share", '"Share" implies togetherness.'),
    "cooperate together":   ("cooperate", '"Cooperate" implies togetherness.'),
    "plan ahead":           ("plan", '"Plan" implies looking ahead.'),
    "think ahead":          ("think ahead", 'This is acceptable.'),  # skip
    "surrounded on all sides": ("surrounded", '"Surrounded" implies all sides.'),
    # Wordy phrases → concise replacements
    "due to the fact that": ("because", 'Use "because" instead.'),
    "in spite of the fact that": ("although", 'Use "although" instead.'),
    "in the event that":    ("if", 'Use "if" instead.'),
    "at this point in time":("now", 'Use "now" instead.'),
    "at that point in time":("then", 'Use "then" instead.'),
    "in the near future":   ("soon", 'Use "soon" instead.'),
    "on a daily basis":     ("daily", 'Use "daily" instead.'),
    "on a regular basis":   ("regularly", 'Use "regularly" instead.'),
    "in close proximity to":("near", 'Use "near" instead.'),
    "for the purpose of":   ("to", 'Use "to" instead.'),
    "in order to":          ("to", 'Use "to" instead.'),
    "with regard to":       ("regarding", 'Use "regarding" instead.'),
    "with respect to":      ("regarding", 'Use "regarding" instead.'),
    "in terms of":          ("regarding", 'Consider "regarding" or restructure.'),
    "make a decision":      ("decide", 'Use "decide" instead.'),
    "make a choice":        ("choose", 'Use "choose" instead.'),
    "give consideration to":("consider", 'Use "consider" instead.'),
    "take into consideration": ("consider", 'Use "consider" instead.'),
}

# Absolute adjectives — cannot be qualified with "very" / "quite" / "more"
_ABSOLUTE_ADJECTIVES = {
    "unique", "perfect", "infinite", "eternal", "absolute", "universal",
    "complete", "entire", "total", "impossible", "dead", "pregnant",
    "fatal", "circular", "square", "identical", "unanimous",
    "simultaneous", "perpendicular", "parallel", "vertical", "horizontal",
}
_QUALIFIERS = {"very", "quite", "more", "most", "completely", "totally",
               "absolutely", "rather", "extremely", "incredibly"}


@dataclass
class RedundancyIssue:
    sentence: str
    sentence_index: int
    redundant_phrase: str
    concise_form: str
    explanation: str
    rule_id: str = "REDUNDANCY"

    def to_dict(self) -> dict:
        return {
            "error_type": "Redundancy / Wordiness",
            "sentence": self.sentence,
            "sentence_index": self.sentence_index,
            "redundant_phrase": self.redundant_phrase,
            "concise_form": self.concise_form,
            "explanation": self.explanation,
            "rule_id": self.rule_id,
        }


class RedundancyDetector:
    """Detects pleonasms, tautologies, and wordy phrases."""

    def __init__(self):
        # Sort longest phrases first to avoid partial matches
        self._patterns: List[Tuple[re.Pattern, str, str]] = []
        for phrase in sorted(REDUNDANT_PHRASES, key=len, reverse=True):
            concise, explanation = REDUNDANT_PHRASES[phrase]
            if "acceptable" in explanation or concise == phrase:
                continue
            self._patterns.append((
                re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE),
                concise,
                explanation,
            ))

        # Build absolute-adjective checker
        self._abs_adj_re = re.compile(
            r"\b(" + "|".join(re.escape(q) for q in _QUALIFIERS) + r")\s+"
            r"(" + "|".join(re.escape(a) for a in _ABSOLUTE_ADJECTIVES) + r")\b",
            re.IGNORECASE,
        )

    def detect(self, sentences: List[str]) -> List[RedundancyIssue]:
        issues: List[RedundancyIssue] = []
        for idx, sentence in enumerate(sentences):
            issues.extend(self._check_redundant_phrases(idx, sentence))
            issues.extend(self._check_absolute_adjectives(idx, sentence))
        return issues

    def _check_redundant_phrases(self, sent_idx: int, sentence: str) -> List[RedundancyIssue]:
        issues = []
        flagged_spans: List[Tuple[int, int]] = []
        lower = sentence.lower()

        for pattern, concise, explanation in self._patterns:
            m = pattern.search(lower)
            if not m:
                continue
            start, end = m.start(), m.end()
            if any(s <= start < e or s < end <= e for s, e in flagged_spans):
                continue
            flagged_spans.append((start, end))
            issues.append(RedundancyIssue(
                sentence=sentence,
                sentence_index=sent_idx,
                redundant_phrase=sentence[start:end],
                concise_form=concise,
                explanation=explanation,
                rule_id="REDUNDANCY_PLEONASM",
            ))
        return issues

    def _check_absolute_adjectives(self, sent_idx: int, sentence: str) -> List[RedundancyIssue]:
        issues = []
        for m in self._abs_adj_re.finditer(sentence):
            qualifier = m.group(1)
            adjective = m.group(2)
            issues.append(RedundancyIssue(
                sentence=sentence,
                sentence_index=sent_idx,
                redundant_phrase=m.group(0),
                concise_form=adjective,
                explanation=(
                    f'"{adjective}" is an absolute adjective and cannot be '
                    f'qualified with "{qualifier}". Use just "{adjective}".'
                ),
                rule_id="REDUNDANCY_ABSOLUTE_ADJ",
            ))
        return issues
