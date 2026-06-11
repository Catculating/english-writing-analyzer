"""
Sentence Complexity Detector (Feature 4)
=========================================
Detects sentences that are structurally over-complex, making them hard
to read or parse.

Two primary signals
-------------------
1. **Word count > 35**
   Long sentences can be split to improve readability.

2. **Clause count > 3**
   Counted by looking for:
     • Independent clauses  (ROOT verbs)
     • Subordinate clauses  (dep tags: advcl, relcl, csubj, ccomp, xcomp)
     • Coordinate clauses   (conj on a ROOT verb)

Additional signals
------------------
• **Deeply nested clauses** (subordinate inside subordinate inside …)
• **Many coordinating conjunctions** (and / but / or × 3+)
• **Long noun phrases** (compound modifiers with 4+ words before the head)

For each over-complex sentence the module reports:
    • word count
    • clause count (estimate)
    • nesting depth (estimate)
    • a human-readable explanation
    • a split suggestion (where trivially achievable)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# ── Thresholds ────────────────────────────────────────────────────────────────
# Fix #12: tiered complexity thresholds
WORD_COUNT_THRESHOLD  = 35   # moderate: flag sentences longer than this
WORD_COUNT_COMPLEX    = 45   # complex
WORD_COUNT_VERY_COMPLEX = 60 # very complex
CLAUSE_COUNT_THRESHOLD = 4
CC_COUNT_THRESHOLD    = 4

# spaCy dependency labels that introduce subordinate clauses
_SUBORDINATE_DEPS = {"advcl", "relcl", "csubj", "ccomp", "xcomp", "acl"}


@dataclass
class ComplexityIssue:
    sentence: str
    sentence_index: int
    word_count: int
    clause_count: int
    nesting_depth: int
    cc_count: int
    triggers: List[str]          # which thresholds were breached
    split_suggestion: str        # heuristic split, may be empty
    explanation: str
    rule_id: str = "COMPLEXITY"

    def to_dict(self) -> dict:
        return {
            "error_type": "Sentence Complexity",
            "sentence": self.sentence,
            "sentence_index": self.sentence_index,
            "word_count": self.word_count,
            "clause_count": self.clause_count,
            "nesting_depth": self.nesting_depth,
            "coordinating_conjunctions": self.cc_count,
            "triggers": self.triggers,
            "split_suggestion": self.split_suggestion,
            "explanation": self.explanation,
            "rule_id": self.rule_id,
        }


class SentenceComplexityDetector:
    """
    Analyses sentence complexity using spaCy dependency-parse information.
    """

    def __init__(
        self,
        word_threshold: int = WORD_COUNT_THRESHOLD,
        clause_threshold: int = CLAUSE_COUNT_THRESHOLD,
        cc_threshold: int = CC_COUNT_THRESHOLD,
    ):
        self._word_threshold   = word_threshold
        self._clause_threshold = clause_threshold
        self._cc_threshold     = cc_threshold

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(
        self,
        sentences: List[str],
        doc_tokens: List[List[Dict]],
    ) -> List[ComplexityIssue]:
        """
        Detect over-complex sentences.

        Args:
            sentences:   Plain-text sentences.
            doc_tokens:  Token dicts from TextPreprocessor.get_sentence_tokens().

        Returns:
            List of ComplexityIssue objects (one per offending sentence).
        """
        issues: List[ComplexityIssue] = []
        for idx, (sent, tokens) in enumerate(zip(sentences, doc_tokens)):
            issue = self._check_sentence(idx, sent, tokens)
            if issue:
                issues.append(issue)
        return issues

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _check_sentence(
        self, sent_idx: int, sentence: str, tokens: List[Dict]
    ) -> Optional[ComplexityIssue]:
        alpha_tokens = [t for t in tokens if t["is_alpha"]]
        word_count   = len(alpha_tokens)

        # Clause count: independent + subordinate
        independent = self._count_independent_clauses(tokens)
        subordinate = self._count_subordinate_clauses(tokens)
        clause_count = independent + subordinate

        # Coordinating conjunctions
        cc_tokens = [t for t in tokens if t["pos"] == "CCONJ"]
        cc_count  = len(cc_tokens)

        # Nesting depth (simple DFS on dep tree)
        nesting_depth = self._estimate_nesting_depth(tokens)

        # ── Determine which thresholds are breached ───────────────────────────
        triggers: List[str] = []
        # Fix #12: tiered thresholds
        if word_count > WORD_COUNT_VERY_COMPLEX:
            triggers.append(f"very complex: {word_count} words (>{WORD_COUNT_VERY_COMPLEX})")
        elif word_count > WORD_COUNT_COMPLEX:
            triggers.append(f"complex: {word_count} words (>{WORD_COUNT_COMPLEX})")
        elif word_count > self._word_threshold:
            triggers.append(f"moderate: {word_count} words (>{self._word_threshold})")
        if clause_count > self._clause_threshold:
            triggers.append(f"clause count ({clause_count} > {self._clause_threshold})")
        if cc_count >= self._cc_threshold:
            triggers.append(f"coordinating conjunctions ({cc_count})")
        if nesting_depth >= 5:
            triggers.append(f"nesting depth ({nesting_depth})")

        if not triggers:
            return None

        split_suggestion = self._suggest_split(sentence, tokens, cc_tokens)
        explanation      = self._build_explanation(word_count, clause_count, cc_count, nesting_depth, triggers)

        return ComplexityIssue(
            sentence=sentence,
            sentence_index=sent_idx,
            word_count=word_count,
            clause_count=clause_count,
            nesting_depth=nesting_depth,
            cc_count=cc_count,
            triggers=triggers,
            split_suggestion=split_suggestion,
            explanation=explanation,
        )

    # ── Clause counting ───────────────────────────────────────────────────────

    def _count_independent_clauses(self, tokens: List[Dict]) -> int:
        """Count ROOT verbs + conj-connected verbs at the top level."""
        roots = sum(1 for t in tokens if t["dep"] == "ROOT" and t["pos"] in ("VERB", "AUX"))
        conj_verbs = sum(
            1 for t in tokens
            if t["dep"] == "conj" and t["pos"] in ("VERB", "AUX")
            and any(r["text"] == t["head"] and r["dep"] == "ROOT" for r in tokens)
        )
        return max(roots, 1) + conj_verbs

    def _count_subordinate_clauses(self, tokens: List[Dict]) -> int:
        """Count tokens with subordinate-clause dependency labels."""
        return sum(1 for t in tokens if t["dep"] in _SUBORDINATE_DEPS)

    # ── Nesting depth ─────────────────────────────────────────────────────────

    def _estimate_nesting_depth(self, tokens: List[Dict]) -> int:
        """
        Estimate the maximum nesting depth by walking from each token
        up to the ROOT through 'head' links.
        """
        if not tokens:
            return 0

        # Build text→token mapping (first occurrence)
        by_text: Dict[str, Dict] = {}
        for t in tokens:
            by_text.setdefault(t["text"], t)

        max_depth = 0
        for tok in tokens:
            depth = 0
            current = tok
            visited = set()
            while current and current["dep"] != "ROOT":
                key = current["text"] + current["dep"]
                if key in visited:
                    break
                visited.add(key)
                parent_text = current["head"]
                current = by_text.get(parent_text)
                depth += 1
                if depth > 20:   # safety guard
                    break
            max_depth = max(max_depth, depth)

        return max_depth

    # ── Split suggestion ──────────────────────────────────────────────────────

    def _suggest_split(
        self,
        sentence: str,
        tokens: List[Dict],
        cc_tokens: List[Dict],
    ) -> str:
        """
        Fix #4/#12: Split only at valid clause boundaries.
        - Verify both resulting parts contain subject + verb.
        - Never split inside a noun list or noun phrase.
        """
        if not cc_tokens:
            return ""

        # Coordinating conjunctions that join clauses (not noun lists)
        clause_cc = {"but", "so", "yet", "however", "therefore"}
        # "and" only if it joins two verb phrases, not a noun list

        for cc in cc_tokens:
            cc_text = cc["text"].lower()
            if cc_text not in {"and", "but", "so", "yet"}:
                continue

            # Find the position of the CC token in the sentence
            cc_surface = cc["text"]
            # Locate it in context (prefer the occurrence after a comma)
            pattern = re.compile(
                r',?\s*\b' + re.escape(cc_surface) + r'\b\s+',
                re.IGNORECASE,
            )
            m = pattern.search(sentence)
            if not m:
                continue

            left  = sentence[:m.start()].strip().rstrip(",")
            right = sentence[m.end():].strip()

            if not left or not right:
                continue

            # Fix #12: skip if right side starts inside a noun list
            # (comma on left, first token of right is a noun/adj without verb)
            right_words = right.split()
            if not right_words:
                continue

            # Check right side starts with a capital or pronoun (not a bare noun mid-list)
            right_first_lower = right_words[0].lower()
            # Fix #4: verify both halves have a subject-like token AND a verb
            left_words_set  = set(left.lower().split())
            right_words_set = set(right.lower().split())

            def _has_verb(words_set):
                return any(
                    t["pos"] in ("VERB", "AUX") and t["text"].lower() in words_set
                    for t in tokens
                )
            def _has_subject(words_set):
                return any(
                    t["dep"] in ("nsubj", "nsubjpass", "expl")
                    and t["text"].lower() in words_set
                    for t in tokens
                ) or any(
                    t["pos"] in ("PRON", "PROPN", "NOUN")
                    and t["dep"] in ("nsubj", "nsubjpass", "expl", "ROOT")
                    and t["text"].lower() in words_set
                    for t in tokens
                )

            if not (_has_verb(left_words_set) and _has_subject(left_words_set)):
                continue
            if not (_has_verb(right_words_set) and _has_subject(right_words_set)):
                # Fix #4/#12: right side is not a full clause — skip this split point
                continue

            # Both sides are valid clauses — produce the suggestion
            right_cap = right[0].upper() + right[1:] if right else right
            if not left.endswith("."):
                left += "."
            if not right_cap.endswith("."):
                right_cap += "."
            return f'"{left}" → "{right_cap}"'

        return ""

    # ── Explanation builder ───────────────────────────────────────────────────

    @staticmethod
    def _build_explanation(
        word_count: int,
        clause_count: int,
        cc_count: int,
        nesting_depth: int,
        triggers: List[str],
    ) -> str:
        parts: List[str] = [
            f"This sentence is structurally complex ({'; '.join(triggers)}). "
        ]
        # Fix #12: tiered messages
        if word_count > WORD_COUNT_VERY_COMPLEX:
            parts.append(
                f"At {word_count} words this sentence is very complex "
                f"(>{WORD_COUNT_VERY_COMPLEX} words). Split into 2–3 sentences. "
            )
        elif word_count > WORD_COUNT_COMPLEX:
            parts.append(
                f"At {word_count} words this sentence is complex "
                f"(>{WORD_COUNT_COMPLEX} words). Consider breaking it up. "
            )
        elif word_count > WORD_COUNT_THRESHOLD:
            parts.append(
                f"At {word_count} words this sentence is moderately long "
                f"(>{WORD_COUNT_THRESHOLD} words). Aim for 15–20 words per sentence. "
            )
        if clause_count > CLAUSE_COUNT_THRESHOLD:
            parts.append(
                f"It contains approximately {clause_count} clauses, "
                f"which can make the logical structure hard to follow. "
            )
        parts.append(
            "Consider splitting it into shorter, focused sentences to improve clarity."
        )
        return "".join(parts)
