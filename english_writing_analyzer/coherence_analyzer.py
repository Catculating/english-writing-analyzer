"""
Coherence & Transition Suggestion Module (Feature 5)
======================================================
Analyses discourse-level coherence by examining:

  1. **Weak / overused transitions** — common but vague connectors that
     could be replaced with more precise alternatives.
     e.g. "After this" → "Subsequently", "Then", "Following this"

  2. **Missing transitions** — consecutive sentences whose opening words
     suggest a relationship (contrast, addition, cause, …) that is not
     explicitly signalled by a transition phrase.

  3. **Abrupt topic shifts** — consecutive sentences that share no
     content words, implying an unexplained change of subject.

  4. **Redundant / circular transitions** — transitional phrases used
     back-to-back that say the same thing.

The module operates purely on sentence text (no spaCy dep-parse needed)
but can optionally use token dicts for richer analysis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Tuple
import logging

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Reference tables
# ═══════════════════════════════════════════════════════════════════════════════

# Weak / overused transition → stronger alternatives
WEAK_TRANSITIONS: Dict[str, List[str]] = {
    # Time / sequence
    "after this":         ["Subsequently", "Following this", "Thereafter", "Next"],
    "after that":         ["Subsequently", "Thereafter", "Afterwards", "Following that"],
    "and then":           ["Subsequently", "Then", "Next", "Afterwards"],
    "then":               ["Subsequently", "Next", "Thereafter", "Following this"],
    "after":              ["Following", "Subsequent to", "Once"],
    "before":             ["Prior to", "Preceding", "In advance of"],
    "soon":               ["Shortly afterwards", "Before long", "Imminently"],
    "next":               ["Subsequently", "The following step", "Thereafter"],
    "later":              ["Subsequently", "At a later stage", "In due course"],
    "finally":            ["Ultimately", "In conclusion", "To conclude", "Last"],
    "lastly":             ["Finally", "In conclusion", "To summarise"],
    "first of all":       ["First and foremost", "To begin with", "Initially"],
    "first":              ["Initially", "To begin with", "In the first instance"],
    "second":             ["Furthermore", "In addition", "Additionally"],
    "third":              ["Moreover", "Furthermore", "Additionally"],

    # Addition
    "also":               ["Furthermore", "Moreover", "In addition", "Additionally"],
    "and":                ["Furthermore", "Moreover", "Additionally", "In addition"],
    "too":                ["As well", "Likewise", "Additionally"],
    "plus":               ["Furthermore", "In addition", "Additionally", "Moreover"],
    "besides":            ["Furthermore", "In addition", "Moreover"],
    "in addition":        ["Moreover", "Furthermore", "Additionally"],
    "additionally":       ["Moreover", "Furthermore", "Beyond this"],

    # Contrast
    "but":                ["However", "Nevertheless", "Nonetheless", "In contrast"],
    "however":            ["Nevertheless", "Nonetheless", "On the other hand", "That said"],
    "yet":                ["Nevertheless", "Nonetheless", "Even so"],
    "still":              ["Nevertheless", "Even so", "Notwithstanding"],
    "although":           ["Even though", "Whilst", "Despite the fact that"],
    "even though":        ["Although", "Whilst", "Despite the fact that"],
    "on the other hand":  ["Conversely", "In contrast", "By contrast"],
    "in contrast":        ["Conversely", "On the other hand", "By comparison"],

    # Cause / effect
    "so":                 ["Therefore", "Consequently", "As a result", "Thus"],
    "therefore":          ["Consequently", "As a result", "Hence", "Thus"],
    "because":            ["Since", "As", "Given that", "Due to the fact that"],
    "since":              ["Because", "Given that", "As"],
    "thus":               ["Therefore", "Consequently", "As a result", "Hence"],
    "hence":              ["Therefore", "Consequently", "Thus", "As a result"],
    "as a result":        ["Consequently", "Therefore", "Thus", "Hence"],
    "that's why":         ["This is why", "For this reason", "Consequently"],

    # Illustration
    "for example":        ["For instance", "To illustrate", "As an example"],
    "for instance":       ["For example", "To illustrate", "As a case in point"],
    "like":               ["Such as", "For example", "Including"],
    "such as":            ["For example", "For instance", "Including"],

    # Summary / conclusion
    "in conclusion":      ["To conclude", "In summary", "To summarise", "Ultimately"],
    "to sum up":          ["In summary", "To conclude", "In essence"],
    "in summary":         ["To conclude", "In conclusion", "To summarise"],
    "overall":            ["In summary", "On the whole", "In general", "Broadly speaking"],
    "in general":         ["Generally", "On the whole", "Broadly speaking"],
    "basically":          ["Fundamentally", "In essence", "At its core", "Essentially"],
    "essentially":        ["Fundamentally", "At its core", "In essence"],

    # Clarification
    "in other words":     ["That is to say", "To put it differently", "To clarify"],
    "that is":            ["Namely", "To be specific", "In other words"],
    "i.e.":               ["That is", "Namely", "Specifically"],
    "e.g.":               ["For example", "For instance", "Such as"],
}

# Sentence-opening patterns that *should* typically be paired with a
# specific type of transition in the preceding sentence
_CONTRAST_OPENERS  = re.compile(
    r"^(however|but|yet|although|despite|even though|on the other hand|in contrast)\b",
    re.IGNORECASE,
)
_ADDITION_OPENERS  = re.compile(
    r"^(also|furthermore|moreover|in addition|additionally|besides|likewise)\b",
    re.IGNORECASE,
)
_CAUSE_OPENERS     = re.compile(
    r"^(therefore|thus|hence|consequently|as a result|so|for this reason)\b",
    re.IGNORECASE,
)
_SEQUENCE_OPENERS  = re.compile(
    r"^(first|second|third|next|then|after|finally|lastly|subsequently|meanwhile)\b",
    re.IGNORECASE,
)

# Detect existing transition at the start of a sentence (first 6 words)
_TRANSITION_PRESENT = re.compile(
    r"^(" + "|".join(re.escape(k) for k in sorted(WEAK_TRANSITIONS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Data model
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class CoherenceIssue:
    issue_type: str       # "weak_transition" | "missing_transition" | "abrupt_shift" | "redundant_transition"
    sentence_index: int
    sentence: str
    found_transition: Optional[str]       # the weak phrase detected
    alternatives: List[str]               # better transitions to use
    explanation: str
    rule_id: str = "COHERENCE"

    def to_dict(self) -> dict:
        return {
            "error_type": f"Coherence / Transition ({self.issue_type.replace('_', ' ').title()})",
            "sentence_index": self.sentence_index,
            "sentence": self.sentence,
            "found_transition": self.found_transition,
            "suggested_alternatives": self.alternatives,
            "explanation": self.explanation,
            "rule_id": self.rule_id,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# Analyser
# ═══════════════════════════════════════════════════════════════════════════════

class CoherenceAnalyzer:
    """
    Analyses discourse-level coherence and suggests better transition phrases.
    """

    #: Transitions that are perfectly fine in narrative/informal writing.
    NARRATIVE_OK = {"and", "but", "so", "yet", "or", "also", "then", "next", "first",
                    "second", "third", "finally", "lastly", "later", "soon", "before",
                    "after", "since", "when"}

    def __init__(self, abrupt_shift_threshold: int = 1, mode: str = "academic"):
        """
        Args:
            abrupt_shift_threshold: Minimum shared content words between consecutive
                                    sentences to avoid abrupt-shift flag. 0 = disable.
            mode: "academic" flags weak transitions including common connectors.
                  "narrative" skips simple connectors like and/but/so/then.
        """
        # Fix #9: mode-aware detection
        self._abrupt_threshold = abrupt_shift_threshold
        self._semantic_shift_threshold = 0.15
        self._semantic_lowflow_threshold = 0.25
        self._mode = mode  # "academic" | "narrative"

        # Pre-compile weak-transition patterns (longest first to avoid partial matches)
        self._weak_patterns: List[Tuple[re.Pattern, str, List[str]]] = []
        for phrase in sorted(WEAK_TRANSITIONS, key=len, reverse=True):
            # Fix #9: in narrative mode, skip simple connectors
            if mode == "narrative" and phrase in self.NARRATIVE_OK:
                continue
            pattern = re.compile(
                r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])",
                re.IGNORECASE,
            )
            self._weak_patterns.append((pattern, phrase, WEAK_TRANSITIONS[phrase]))

    # ── Public API ────────────────────────────────────────────────────────────

    def analyse(
        self,
        sentences: List[str],
        doc_tokens: Optional[List[List[Dict]]] = None,
        sentence_vectors: Optional[List[Dict]] = None,
    ) -> List[CoherenceIssue]:
        """
        Run coherence analysis.

        Args:
            sentences:   List of plain-text sentences.
            doc_tokens:  Optional token dicts (used for abrupt-shift detection).

        Returns:
            List of CoherenceIssue objects.
        """
        issues: List[CoherenceIssue] = []

        for idx, sentence in enumerate(sentences):
            issues.extend(self._detect_weak_transitions(idx, sentence))

        if len(sentences) > 1:
            issues.extend(self._detect_abrupt_shifts(sentences, doc_tokens, sentence_vectors))
            issues.extend(self._detect_redundant_transitions(sentences))

        return issues

    # ── Weak transitions ──────────────────────────────────────────────────────

    def _detect_weak_transitions(
        self, sent_idx: int, sentence: str
    ) -> List[CoherenceIssue]:
        """Flag known weak/overused transition phrases."""
        issues: List[CoherenceIssue] = []
        flagged_spans: List[Tuple[int, int]] = []

        # Check first ~10 words for sentence-opening transitions
        opening = " ".join(sentence.split()[:10]).lower()

        for pattern, phrase, alternatives in self._weak_patterns:
            match = pattern.search(opening)
            if match:
                # Avoid overlapping matches
                start, end = match.start(), match.end()
                if any(s <= start < e or s < end <= e for s, e in flagged_spans):
                    continue
                flagged_spans.append((start, end))

                issues.append(
                    CoherenceIssue(
                        issue_type="weak_transition",
                        sentence_index=sent_idx,
                        sentence=sentence,
                        found_transition=phrase,
                        alternatives=alternatives[:4],
                        explanation=(
                            f'"{phrase.title()}" is a common but vague transition. '
                            f"For more precise or formal writing, consider: "
                            f"{', '.join(alternatives[:3])}."
                        ),
                        rule_id="COHERENCE_WEAK_TRANSITION",
                    )
                )
                break  # one weak-transition issue per sentence is enough

        return issues

    # ── Abrupt shifts ─────────────────────────────────────────────────────────

    def _detect_abrupt_shifts(
        self,
        sentences: List[str],
        doc_tokens: Optional[List[List[Dict]]],
        sentence_vectors: Optional[List[Dict]],
    ) -> List[CoherenceIssue]:
        """
        Fix #16: Paragraph-level flow analysis using Jaccard similarity.

        Detects:
          1. Topic shifts: Jaccard similarity between consecutive sentences < threshold.
          2. Missing logical connectors: sentences that assert cause/contrast/sequence
             without an appropriate transition.
          3. Logical jumps: abrupt switch from one semantic group to another.
        """
        if self._abrupt_threshold <= 0:
            return []

        issues: List[CoherenceIssue] = []

        for idx in range(1, len(sentences)):
            prev_words = self._content_words(sentences[idx - 1], doc_tokens, idx - 1)
            curr_words = self._content_words(sentences[idx], doc_tokens, idx)

            # Prefer semantic similarity if vectors are available
            sem_sim = None
            if sentence_vectors and idx < len(sentence_vectors):
                v1 = sentence_vectors[idx - 1]
                v2 = sentence_vectors[idx]
                if v1.get("vector_norm", 0.0) > 0.0 and v2.get("vector_norm", 0.0) > 0.0:
                    dot = float(v1["vector"].dot(v2["vector"]))
                    sem_sim = dot / (v1["vector_norm"] * v2["vector_norm"])

            # Fix #16: Jaccard similarity = |A∩B| / |A∪B|
            union = prev_words | curr_words
            intersection = prev_words & curr_words
            jaccard = len(intersection) / len(union) if union else 0.0

            curr_sentence = sentences[idx].strip()
            prev_sentence = sentences[idx - 1].strip()

            # Skip if sentence already has a transition opener
            has_transition = bool(_TRANSITION_PRESENT.match(curr_sentence))
            if has_transition:
                continue

            # Fix #16: classify the type of logical jump
            if sem_sim is not None:
                abrupt = sem_sim < self._semantic_shift_threshold
                low_flow = sem_sim < self._semantic_lowflow_threshold
            else:
                abrupt = jaccard == 0.0
                low_flow = jaccard < 0.12

            if abrupt and len(curr_words) > 3 and len(prev_words) > 3:
                # Complete topic shift — no shared content words at all
                issues.append(CoherenceIssue(
                    issue_type="abrupt_topic_shift",
                    sentence_index=idx,
                    sentence=curr_sentence,
                    found_transition=None,
                    alternatives=[
                        "Furthermore,", "In addition,", "However,",
                        "On another note,", "Turning to …,",
                    ],
                    explanation=(
                        f"Abrupt topic shift: no content words shared with the "
                        f"previous sentence. "
                        f"Consider adding a transitional phrase."
                    ),
                    rule_id="COHERENCE_TOPIC_SHIFT",
                ))
            elif low_flow and len(curr_words) > 4 and len(prev_words) > 4:
                # Low similarity — possible logical jump
                issues.append(CoherenceIssue(
                    issue_type="low_paragraph_flow",
                    sentence_index=idx,
                    sentence=curr_sentence,
                    found_transition=None,
                    alternatives=[
                        "Additionally,", "Furthermore,", "However,",
                        "Building on this,", "In contrast,",
                    ],
                    explanation=(
                        f"Low sentence similarity with the previous sentence may "
                        f"indicate a logical jump. "
                        f"Consider linking these ideas more explicitly."
                    ),
                    rule_id="COHERENCE_LOW_FLOW",
                ))

            # Fix #16: detect missing connector for cause-effect sentences
            cause_words = {"because", "since", "therefore", "thus", "so", "hence",
                           "consequently", "result", "caused", "led", "due"}
            contrast_words = {"but", "however", "although", "despite", "yet",
                              "while", "whereas", "even though", "on the other hand"}
            curr_lower = curr_sentence.lower()
            prev_lower = prev_sentence.lower()

            # If previous sentence has a cause word but current has no connector
            prev_has_cause = any(w in prev_lower.split() for w in cause_words)
            curr_has_contrast = any(w in curr_lower.split() for w in contrast_words)

            if prev_has_cause and not curr_has_contrast and (sem_sim is None and jaccard < 0.12 or sem_sim is not None and sem_sim < 0.22):
                issues.append(CoherenceIssue(
                    issue_type="missing_connector",
                    sentence_index=idx,
                    sentence=curr_sentence,
                    found_transition=None,
                    alternatives=["Therefore,", "As a result,", "Consequently,",
                                  "However,", "Nevertheless,"],
                    explanation=(
                        "The previous sentence implies a cause or result, but this "
                        "sentence lacks a linking connector. Consider starting with "
                        '"Therefore,", "As a result,", or "However,".'
                    ),
                    rule_id="COHERENCE_MISSING_CONNECTOR",
                ))

        return issues

    # ── Redundant transitions ─────────────────────────────────────────────────

    def _detect_redundant_transitions(
        self, sentences: List[str]
    ) -> List[CoherenceIssue]:
        """
        Detect consecutive sentences that both begin with a transition of the
        same semantic category (e.g. two "addition" transitions in a row).
        """
        issues: List[CoherenceIssue] = []

        _category_patterns = [
            ("addition",  _ADDITION_OPENERS),
            ("contrast",  _CONTRAST_OPENERS),
            ("cause",     _CAUSE_OPENERS),
            ("sequence",  _SEQUENCE_OPENERS),
        ]

        for idx in range(1, len(sentences)):
            prev_sent = sentences[idx - 1].strip()
            curr_sent = sentences[idx].strip()

            for category, pattern in _category_patterns:
                if pattern.match(prev_sent) and pattern.match(curr_sent):
                    issues.append(
                        CoherenceIssue(
                            issue_type="redundant_transition",
                            sentence_index=idx,
                            sentence=curr_sent,
                            found_transition=pattern.match(curr_sent).group(),
                            alternatives=[
                                "Vary the transition type or omit one of the transitions."
                            ],
                            explanation=(
                                f"Two consecutive sentences begin with a {category} "
                                f"transition. This can feel repetitive. Try varying the "
                                f"connector type or restructuring one of the sentences."
                            ),
                            rule_id=f"COHERENCE_REDUNDANT_{category.upper()}",
                        )
                    )
                    break   # one category per pair
        return issues

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _content_words(
        sentence: str,
        doc_tokens: Optional[List[List[Dict]]],
        sent_idx: int,
    ) -> Set[str]:
        """Extract a set of content-word lemmas from a sentence."""
        _STOP_POS = {"DET", "ADP", "AUX", "PART", "PUNCT", "SPACE", "CCONJ", "SCONJ", "NUM"}

        if doc_tokens and sent_idx < len(doc_tokens):
            return {
                t["lemma"].lower()
                for t in doc_tokens[sent_idx]
                if t["pos"] not in _STOP_POS and t["is_alpha"] and not t["is_stop"]
                and len(t["lemma"]) > 2
            }
        # Fallback: simple tokenisation
        return {
            w.lower() for w in re.findall(r"\b[a-zA-Z]{3,}\b", sentence)
        }
