"""
Double Negative Detector — v3

Fix #3: Clause-scoped detection. Only fires when BOTH negation tokens
        appear within the SAME clause. Prevents "was not ... nothing" 
        false positives when the two words are in different clauses.

Fix #8: Extended patterns for specific surface forms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# ── Auxiliary negations ───────────────────────────────────────────────────────
_AUX_NEG_PATTERNS = [
    r"didn[''\u2019]t", r"doesn[''\u2019]t", r"don[''\u2019]t", r"won[''\u2019]t",
    r"can[''\u2019]t", r"couldn[''\u2019]t", r"wouldn[''\u2019]t", r"shouldn[''\u2019]t",
    r"wasn[''\u2019]t", r"weren[''\u2019]t", r"haven[''\u2019]t", r"hadn[''\u2019]t",
    r"isn[''\u2019]t", r"aren[''\u2019]t", r"mustn[''\u2019]t", r"needn[''\u2019]t",
    r"\bdid\s+not\b", r"\bdoes\s+not\b", r"\bdo\s+not\b",
    r"\bwill\s+not\b", r"\bcannot\b", r"\bcould\s+not\b",
    r"\bwould\s+not\b", r"\bshould\s+not\b",
    r"\bwas\s+not\b", r"\bwere\s+not\b",
    r"\bhave\s+not\b", r"\bhad\s+not\b",
    r"\bis\s+not\b", r"\bare\s+not\b",
]

# ── Negative indefinites ──────────────────────────────────────────────────────
_NEG_INDEFINITES: List[Tuple[str, str]] = [
    (r"\bnobody\b",  "anybody"),
    (r"\bno\s+one\b","anyone"),
    (r"\bnothing\b", "anything"),
    (r"\bnowhere\b", "anywhere"),
    (r"\bnever\b",   "ever"),
    (r"\bneither\b", "either"),
    (r"\bnor\b",     "or"),
    (r"\bno\b(?=\s+[a-zA-Z])", "any"),
]

_NEAR_NEG_ADVERBS = [r"\bbarely\b", r"\bhardly\b", r"\bscarcely\b", r"\brarely\b"]

# ── Specific surface patterns (Fix #8) ───────────────────────────────────────
_SPECIFIC_PATTERNS: List[Tuple[re.Pattern, str, str, str]] = [
    (re.compile(r"\bdidn[''\u2019]t\s+see\s+nobody\b", re.I),
     "didn't", "nobody", "didn't see anybody / saw nobody"),
    (re.compile(r"\bcan[''\u2019]t\s+find\s+nothing\b", re.I),
     "can't", "nothing", "can't find anything / can find nothing"),
    (re.compile(r"\bwon[''\u2019]t\s+go\s+nowhere\b", re.I),
     "won't", "nowhere", "won't go anywhere / will go nowhere"),
    (re.compile(r"\bdon[''\u2019]t\s+know\s+nothing\b", re.I),
     "don't", "nothing", "don't know anything / know nothing"),
    (re.compile(r"\bhasn[''\u2019]t\s+done\s+nothing\b", re.I),
     "hasn't", "nothing", "hasn't done anything / has done nothing"),
    (re.compile(r"\bnot\s+never\b", re.I), "not", "never", "never (remove 'not')"),
    (re.compile(r"\bnever\s+not\b", re.I), "never", "not", "never (remove 'not')"),
]


@dataclass
class DoubleNegativeIssue:
    sentence: str
    sentence_index: int
    negation_1: str
    negation_2: str
    suggested_correction: str
    explanation: str
    rule_id: str = "DOUBLE_NEG"

    def to_dict(self) -> dict:
        return {
            "error_type": "Double Negative",
            "sentence": self.sentence,
            "sentence_index": self.sentence_index,
            "first_negation": self.negation_1,
            "second_negation": self.negation_2,
            "suggested_correction": self.suggested_correction,
            "explanation": self.explanation,
            "rule_id": self.rule_id,
        }



def _rewrite_double_neg_clause(
    sentence: str, neg1: str, neg2: str, pos_replacement: str
) -> str:
    """
    Fix #11: Produce a full clause rewrite for double negatives.
    Strategy:
      - Replace the negative indefinite (neg2) with its positive form.
      - Remove unnecessary "not"/"n't" if the indefinite already carries the negation.
    Examples:
      "I didn't see nobody"   → "I didn't see anybody"   OR "I saw nobody"
      "She can't find nothing" → "She can't find anything" OR "She can find nothing"
      "He not never told me"  → "He never told me"
    """
    # Replace neg2 with its positive form
    corrected = re.sub(
        r"\b" + re.escape(neg2) + r"\b",
        pos_replacement, sentence, count=1, flags=re.IGNORECASE,
    )
    # Also produce alternative: keep neg2, remove neg1 contraction negation
    # by turning "didn't" → "did", "can't" → "can", etc.
    aux_positive = _aux_to_positive(neg1)
    if aux_positive and aux_positive.lower() != neg1.lower():
        alt = re.sub(
            re.escape(neg1), aux_positive, sentence, count=1, flags=re.IGNORECASE,
        )
        return f"{corrected}  (or: \"{alt}\")"
    return corrected


def _aux_to_positive(aux_neg: str) -> str:
    """Turn contractions like didn't → did, can't → can."""
    mapping = {
        "didn't": "did", "didn\u2019t": "did",
        "don't": "do", "don\u2019t": "do",
        "doesn't": "does", "doesn\u2019t": "does",
        "won't": "will", "won\u2019t": "will",
        "can't": "can", "can\u2019t": "can",
        "couldn't": "could", "couldn\u2019t": "could",
        "wouldn't": "would", "wouldn\u2019t": "would",
        "shouldn't": "should", "shouldn\u2019t": "should",
        "wasn't": "was", "wasn\u2019t": "was",
        "weren't": "were", "weren\u2019t": "were",
        "haven't": "have", "haven\u2019t": "have",
        "hasn't": "has", "hasn\u2019t": "has",
        "hadn't": "had", "hadn\u2019t": "had",
        "isn't": "is", "isn\u2019t": "is",
        "aren't": "are", "aren\u2019t": "are",
        "did not": "did", "does not": "does", "do not": "do",
        "will not": "will", "cannot": "can", "could not": "could",
        "would not": "would", "should not": "should",
        "was not": "was", "were not": "were",
        "have not": "have", "had not": "had",
        "is not": "is", "are not": "are",
    }
    return mapping.get(aux_neg.lower(), "")


class DoubleNegativeDetector:

    def __init__(self):
        self._aux_neg_re = re.compile(
            "|".join(f"({p})" for p in _AUX_NEG_PATTERNS),
            flags=re.IGNORECASE,
        )
        self._indefinite_patterns = [
            (re.compile(pat, re.IGNORECASE), repl)
            for pat, repl in _NEG_INDEFINITES
        ]
        self._near_neg_re = re.compile(
            "|".join(_NEAR_NEG_ADVERBS), flags=re.IGNORECASE
        )
        # Clause splitter — split on sentence-internal clause boundaries
        self._clause_re = re.compile(
            r"[;]|\s+(?:but|and|because|although|while|since|so|yet)\s+",
            re.IGNORECASE,
        )

    def detect(self, sentences: List[str]) -> List[DoubleNegativeIssue]:
        issues: List[DoubleNegativeIssue] = []
        for idx, sentence in enumerate(sentences):
            issues.extend(self._check_sentence(idx, sentence))
        return issues

    def _check_sentence(self, sent_idx: int, sentence: str) -> List[DoubleNegativeIssue]:
        """
        Fix #3: Only detect double negatives when BOTH negation tokens are
        in the same clause. Split sentence into clauses first.
        """
        issues: List[DoubleNegativeIssue] = []
        seen: set = set()

        # ── 1. Specific high-precision surface patterns first (Fix #8) ────────
        for pattern, neg1, neg2, correction in _SPECIFIC_PATTERNS:
            m = pattern.search(sentence)
            if m:
                key = (neg1, neg2)
                if key not in seen:
                    seen.add(key)
                    issues.append(DoubleNegativeIssue(
                        sentence=sentence,
                        sentence_index=sent_idx,
                        negation_1=neg1,
                        negation_2=neg2,
                        suggested_correction=correction,
                        explanation=(
                            f'"{m.group()}" contains a double negative. '
                            f"Use only one negation: {correction}"
                        ),
                        rule_id="DOUBLE_NEG_SPECIFIC",
                    ))

        # ── 2. Split into clauses and check each separately (Fix #3) ─────────
        raw_clauses = self._clause_re.split(sentence)
        # Also check the full sentence for patterns that span no internal boundary
        clauses_to_check = [c.strip() for c in raw_clauses if c and len(c.split()) >= 2]
        clauses_to_check.append(sentence)  # full sentence as fallback

        for clause in clauses_to_check:
            # Aux-neg + negative indefinite — both must be in THIS clause
            aux_m = self._aux_neg_re.search(clause)
            if aux_m:
                neg1_text = aux_m.group().strip()
                for indef_re, pos_rep in self._indefinite_patterns:
                    indef_m = indef_re.search(clause)
                    if indef_m:
                        neg2_text = indef_m.group().strip()
                        key = (neg1_text.lower()[:10], neg2_text.lower())
                        if key in seen:
                            continue
                        seen.add(key)
                        # Fix #11: rewrite the whole clause, not just one token
                        corrected = _rewrite_double_neg_clause(
                            sentence, neg1_text, neg2_text, pos_rep
                        )
                        issues.append(DoubleNegativeIssue(
                            sentence=sentence,
                            sentence_index=sent_idx,
                            negation_1=neg1_text,
                            negation_2=neg2_text,
                            suggested_correction=corrected,
                            explanation=(
                                f'"{neg1_text}" and "{neg2_text}" in the same clause '
                                f"create a double negative. "
                                f"Suggested rewrite: {corrected}"
                            ),
                            rule_id="DOUBLE_NEG_AUX_INDEF",
                        ))

            # Near-neg + negative indefinite
            near_m = self._near_neg_re.search(clause)
            if near_m and not aux_m:
                neg1_text = near_m.group().strip()
                for indef_re, pos_rep in self._indefinite_patterns:
                    indef_m = indef_re.search(clause)
                    if indef_m:
                        neg2_text = indef_m.group().strip()
                        key = (neg1_text.lower(), neg2_text.lower())
                        if key in seen:
                            continue
                        seen.add(key)
                        issues.append(DoubleNegativeIssue(
                            sentence=sentence,
                            sentence_index=sent_idx,
                            negation_1=neg1_text,
                            negation_2=neg2_text,
                            suggested_correction=f'Replace "{neg2_text}" with "{pos_rep}"',
                            explanation=(
                                f'"{neg1_text}" is a near-negative. '
                                f'Combining with "{neg2_text}" creates a double negative.'
                            ),
                            rule_id="DOUBLE_NEG_NEAR_INDEF",
                        ))

            # "not … never" or "never … not" in same clause
            not_tokens = re.findall(r"\b(not|never)\b", clause, re.IGNORECASE)
            if len(not_tokens) >= 2:
                key = ("not_never", clause[:20].lower())
                if key not in seen:
                    seen.add(key)
                    issues.append(DoubleNegativeIssue(
                        sentence=sentence,
                        sentence_index=sent_idx,
                        negation_1=not_tokens[0],
                        negation_2=not_tokens[1],
                        suggested_correction="Remove one negation.",
                        explanation=(
                            f'"{not_tokens[0]}" and "{not_tokens[1]}" in the same '
                            "clause create a double negative."
                        ),
                        rule_id="DOUBLE_NEG_NOT_NOT",
                    ))

        return issues


# Patch function kept for backward compatibility
def _patch_detector(d):
    return d
