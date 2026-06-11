"""
Subject-Verb Agreement Checker — v2

Fix #3: Added detection of plural noun + singular verb patterns like
        "shopkeepers was arguing", "students was", "people is".
        Also improved detection via regex surface patterns for common mismatches.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# ── Pronoun sets ──────────────────────────────────────────────────────────────
_SINGULAR_PRONOUNS = {"he", "she", "it", "this", "that", "who", "which", "one"}
_PLURAL_PRONOUNS = {"they", "we", "these", "those", "both", "few", "many", "others", "several"}

_INDEFINITE_SINGULAR = {
    "everyone", "everybody", "everything",
    "someone", "somebody", "something",
    "anyone", "anybody", "anything",
    "no one", "nobody", "nothing",
    "each", "either", "neither", "one",
}

# ── Inherently plural nouns (Fix #3) ─────────────────────────────────────────
_ALWAYS_PLURAL_NOUNS = {
    "people", "police", "staff", "faculty", "audience", "committee",
    "government", "team", "class", "group", "couple", "pair",
    "dozen", "majority", "minority", "data", "criteria", "phenomena",
    "media", "bacteria", "alumni", "fungi", "stimuli", "analyses",
    "theses", "hypotheses", "crises", "axes", "indices", "matrices",
}

# ── VBZ surface forms ─────────────────────────────────────────────────────────
_VBZ_SURFACE = {
    "is", "was", "has", "does", "goes", "comes", "makes", "takes",
    "says", "gets", "puts", "runs", "works", "plays", "eats", "drinks",
    "knows", "sees", "shows", "walks", "talks", "gives", "brings",
    "thinks", "wants", "needs", "seems", "appears", "becomes", "remains",
}

# ── VBP surface forms ─────────────────────────────────────────────────────────
_VBP_SURFACE = {
    "are", "were", "have", "do", "go", "come", "make", "take", "say",
    "get", "put", "run", "work", "play", "eat", "drink", "know", "see",
    "show", "walk", "talk", "give", "bring", "think", "want", "need",
    "seem", "appear", "become", "remain",
}

# ── Common surface-level SVA mismatches (Fix #3) ─────────────────────────────
# Pattern: (plural_subject_word, wrong_verb) → correct_verb
_SURFACE_SVA_PATTERNS: List[Tuple[re.Pattern, str, str, str]] = []

def _build_surface_patterns() -> List[Tuple[re.Pattern, str, str, str]]:
    patterns = []
    # Specific high-frequency surface patterns
    mismatches = [
        # plural + singular verb
        (r"\b(shopkeepers?|teachers?|students?|workers?|managers?|people|children)\b\s+(\w+\s+)?(was)\b",
         "was", "were", "Plural subject requires plural verb 'were', not 'was'."),
        (r"\b(shopkeepers?|teachers?|students?|workers?|managers?|people|children)\b\s+(\w+\s+)?(is)\b",
         "is", "are", "Plural subject requires 'are', not 'is'."),
        (r"\b(shopkeepers?|teachers?|students?|workers?|managers?|people|children)\b\s+(\w+\s+)?(has)\b",
         "has", "have", "Plural subject requires 'have', not 'has'."),
        (r"\b(shopkeepers?|teachers?|students?|workers?|managers?|people|children)\b\s+(\w+\s+)?(does)\b",
         "does", "do", "Plural subject requires 'do', not 'does'."),
        # "people is" / "people was"
        (r"\bpeople\s+(is|was|has|does|goes|comes|makes|takes|says|gets|runs|works)\b",
         None, None, "DETECT_VERB"),
        # "data is" — data is technically plural
        (r"\bdata\s+(is|was)\b", None, None, "DETECT_VERB_DATA"),
    ]
    for pat, wrong, correct, explanation in mismatches:
        patterns.append((re.compile(pat, re.IGNORECASE), wrong, correct, explanation))
    return patterns

_SURFACE_SVA_PATTERNS = _build_surface_patterns()


@dataclass
class SubjectVerbIssue:
    sentence: str
    sentence_index: int
    subject_text: str
    verb_text: str
    expected_form: str
    explanation: str
    rule_id: str = "SVA"

    def to_dict(self) -> dict:
        return {
            "error_type": "Subject-Verb Agreement",
            "sentence": self.sentence,
            "sentence_index": self.sentence_index,
            "subject": self.subject_text,
            "incorrect_verb": self.verb_text,
            "suggested_verb": self.expected_form,
            "explanation": self.explanation,
            "rule_id": self.rule_id,
        }


class SubjectVerbChecker:

    @staticmethod
    def _head_matches(child: Dict, head: Dict) -> bool:
        head_i = child.get("head_i")
        if head_i is not None:
            return head_i == head.get("i")
        return child.get("head") == head.get("text")

    def check(
        self,
        sentences: List[str],
        doc_tokens: List[List[Dict]],
    ) -> List[SubjectVerbIssue]:
        issues: List[SubjectVerbIssue] = []
        seen: set = set()

        for idx, (sent, tokens) in enumerate(zip(sentences, doc_tokens)):
            new = self._check_sentence(idx, sent, tokens)
            for issue in new:
                key = (issue.sentence_index, issue.subject_text.lower(), issue.verb_text.lower())
                if key not in seen:
                    seen.add(key)
                    issues.append(issue)

        return issues

    def _check_sentence(self, sent_idx: int, sentence: str, tokens: List[Dict]) -> List[SubjectVerbIssue]:
        issues: List[SubjectVerbIssue] = []

        # ── 1. Dependency-tree based checks ───────────────────────────────────
        root_verbs = [t for t in tokens if t["dep"] == "ROOT" and t["pos"] in ("VERB", "AUX")]
        for root in root_verbs:
            subjects = [
                t for t in tokens
                if t["dep"] in ("nsubj", "nsubjpass") and self._head_matches(t, root)
            ]
            for subj in subjects:
                issue = self._evaluate_pair(sent_idx, sentence, subj, root, tokens)
                if issue:
                    issues.append(issue)

        # ── 2. "There is/are" existential ─────────────────────────────────────
        issues.extend(self._check_existential(sent_idx, sentence, tokens))

        # ── 3. Indefinite pronouns ────────────────────────────────────────────
        issues.extend(self._check_indefinite_pronouns(sent_idx, sentence, tokens))

        # ── 4. Surface regex patterns (Fix #3) ────────────────────────────────
        issues.extend(self._check_surface_patterns(sent_idx, sentence, tokens))

        # ── 5. Plural NNS subject + VBZ verb ─────────────────────────────────
        issues.extend(self._check_plural_noun_singular_verb(sent_idx, sentence, tokens))

        return issues

    def _evaluate_pair(self, sent_idx, sentence, subj, verb, tokens):
        subj_lower = subj["text"].lower()
        verb_lower = verb["text"].lower()
        verb_tag = verb["tag"]
        subj_tag = subj["tag"]

        if verb_tag not in ("VBZ", "VBP", "VB"):
            return None

        # Compound "and" subject → plural
        has_and_conj = any(
            t["dep"] == "conj" and self._head_matches(t, subj)
            and any(c["dep"] == "cc" and c["text"].lower() == "and" for c in tokens)
            for t in tokens
        )
        if has_and_conj and verb_tag == "VBZ":
            return SubjectVerbIssue(
                sentence=sentence, sentence_index=sent_idx,
                subject_text=subj["text"], verb_text=verb["text"],
                expected_form=_to_vbp(verb_lower),
                explanation=f'Compound subjects joined by "and" are plural. Use "{_to_vbp(verb_lower)}".',
                rule_id="SVA_COMPOUND_AND",
            )

        # Always-plural nouns
        if subj_lower in _ALWAYS_PLURAL_NOUNS and verb_tag == "VBZ":
            return SubjectVerbIssue(
                sentence=sentence, sentence_index=sent_idx,
                subject_text=subj["text"], verb_text=verb["text"],
                expected_form=_to_vbp(verb_lower),
                explanation=f'"{subj["text"]}" is plural. Use "{_to_vbp(verb_lower)}" instead of "{verb["text"]}".',
                rule_id="SVA_ALWAYS_PLURAL",
            )

        # Singular pronoun + VBP
        if subj_lower in _SINGULAR_PRONOUNS and verb_tag in ("VBP", "VB") and verb_lower != "be":
            if verb_lower in _VBP_SURFACE:
                return SubjectVerbIssue(
                    sentence=sentence, sentence_index=sent_idx,
                    subject_text=subj["text"], verb_text=verb["text"],
                    expected_form=_to_vbz(verb_lower),
                    explanation=f'"{subj["text"]}" is singular. Use "{_to_vbz(verb_lower)}".',
                    rule_id="SVA_SINGULAR_NEEDS_VBZ",
                )

        # Plural pronoun/noun + VBZ
        subj_is_plural = subj_tag in ("NNS", "NNPS") or subj_lower in _PLURAL_PRONOUNS
        if subj_is_plural and verb_tag == "VBZ" and verb_lower not in ("is",):
            if verb_lower in _VBZ_SURFACE:
                return SubjectVerbIssue(
                    sentence=sentence, sentence_index=sent_idx,
                    subject_text=subj["text"], verb_text=verb["text"],
                    expected_form=_to_vbp(verb_lower),
                    explanation=f'"{subj["text"]}" is plural. Use "{_to_vbp(verb_lower)}".',
                    rule_id="SVA_PLURAL_NEEDS_VBP",
                )
        return None

    def _check_plural_noun_singular_verb(self, sent_idx, sentence, tokens):
        """Fix #3: NNS subject paired with VBZ verb detected via POS tags."""
        issues = []
        for tok in tokens:
            if tok["tag"] not in ("NNS", "NNPS"):
                continue
            if tok["dep"] not in ("nsubj", "nsubjpass"):
                continue
            # Find the governing verb
            verb_tok = next(
                (
                    t for t in tokens
                    if self._head_matches(tok, t) and t["pos"] in ("VERB", "AUX")
                ),
                None,
            )
            if not verb_tok:
                continue
            if verb_tok["tag"] == "VBZ" and verb_tok["text"].lower() in _VBZ_SURFACE:
                correct = _to_vbp(verb_tok["text"].lower())
                issues.append(SubjectVerbIssue(
                    sentence=sentence, sentence_index=sent_idx,
                    subject_text=tok["text"], verb_text=verb_tok["text"],
                    expected_form=correct,
                    explanation=(
                        f'"{tok["text"]}" is plural (ends in -s/-es), '
                        f'so the verb should be "{correct}", not "{verb_tok["text"]}".'
                    ),
                    rule_id="SVA_NNS_VBZ",
                ))
        return issues

    def _check_existential(self, sent_idx, sentence, tokens):
        issues = []
        for tok in tokens:
            if tok["text"].lower() not in ("is", "are", "was", "were"):
                continue
            if not any(t["text"].lower() == "there" for t in tokens):
                continue
            verb_lower = tok["text"].lower()
            verb_pos = next((i for i, t in enumerate(tokens) if t is tok), -1)
            if verb_pos < 0:
                continue
            for ft in tokens[verb_pos + 1:]:
                if ft["pos"] in ("NOUN", "PRON") and not ft["is_punct"]:
                    if ft["tag"] in ("NNS", "NNPS") and verb_lower in ("is", "was"):
                        correct = "are" if verb_lower == "is" else "were"
                        issues.append(SubjectVerbIssue(
                            sentence=sentence, sentence_index=sent_idx,
                            subject_text=ft["text"], verb_text=tok["text"],
                            expected_form=correct,
                            explanation=f'"There {tok["text"]}" with plural noun "{ft["text"]}". Use "there {correct}".',
                            rule_id="SVA_THERE_IS_PLURAL",
                        ))
                    elif ft["tag"] in ("NN", "NNP") and verb_lower in ("are", "were"):
                        correct = "is" if verb_lower == "are" else "was"
                        issues.append(SubjectVerbIssue(
                            sentence=sentence, sentence_index=sent_idx,
                            subject_text=ft["text"], verb_text=tok["text"],
                            expected_form=correct,
                            explanation=f'"There {tok["text"]}" with singular noun "{ft["text"]}". Use "there {correct}".',
                            rule_id="SVA_THERE_ARE_SINGULAR",
                        ))
                    break
        return issues

    def _check_indefinite_pronouns(self, sent_idx, sentence, tokens):
        issues = []
        for tok in tokens:
            if tok["text"].lower() not in _INDEFINITE_SINGULAR:
                continue
            for vtok in tokens:
                if vtok["dep"] == "ROOT" and vtok["pos"] in ("VERB", "AUX") and vtok["tag"] in ("VBP", "VB"):
                    issues.append(SubjectVerbIssue(
                        sentence=sentence, sentence_index=sent_idx,
                        subject_text=tok["text"], verb_text=vtok["text"],
                        expected_form=_to_vbz(vtok["text"].lower()),
                        explanation=(
                            f'"{tok["text"]}" is indefinite singular. '
                            f'Use "{_to_vbz(vtok["text"].lower())}".'
                        ),
                        rule_id="SVA_INDEFINITE_PRONOUN",
                    ))
        return issues

    def _check_surface_patterns(self, sent_idx, sentence, tokens):
        """Fix #3: Catch patterns like 'shopkeepers was arguing'."""
        issues = []
        lower = sentence.lower()
        for pattern_re, wrong_verb, correct_verb, explanation in _SURFACE_SVA_PATTERNS:
            m = pattern_re.search(lower)
            if not m:
                continue
            full_match = m.group(0)
            groups = m.groups()

            if explanation == "DETECT_VERB":
                # "people + VBZ" — find the verb in groups
                subject = groups[0] if groups else "people"
                verb = groups[-1] if groups else ""
                if verb in _VBZ_SURFACE:
                    correct = _to_vbp(verb)
                    issues.append(SubjectVerbIssue(
                        sentence=sentence, sentence_index=sent_idx,
                        subject_text=subject, verb_text=verb,
                        expected_form=correct,
                        explanation=f'"{subject}" is plural. Use "{correct}" instead of "{verb}".',
                        rule_id="SVA_SURFACE_PEOPLE",
                    ))
            elif explanation == "DETECT_VERB_DATA":
                verb = groups[-1] if groups else ""
                correct = "are" if verb == "is" else "were"
                issues.append(SubjectVerbIssue(
                    sentence=sentence, sentence_index=sent_idx,
                    subject_text="data", verb_text=verb,
                    expected_form=correct,
                    explanation=f'"Data" is the plural of "datum". Use "{correct}".',
                    rule_id="SVA_SURFACE_DATA",
                ))
            else:
                subject = groups[0] if groups else ""
                verb_in_match = groups[-1] if groups else wrong_verb or ""
                if verb_in_match and verb_in_match.lower() in _VBZ_SURFACE:
                    cv = correct_verb or _to_vbp(verb_in_match.lower())
                    issues.append(SubjectVerbIssue(
                        sentence=sentence, sentence_index=sent_idx,
                        subject_text=subject, verb_text=verb_in_match,
                        expected_form=cv,
                        explanation=explanation,
                        rule_id="SVA_SURFACE",
                    ))
        return issues


# ── Morphology helpers ─────────────────────────────────────────────────────────

def _to_vbz(base: str) -> str:
    _irr = {"be": "is", "have": "has", "do": "does", "go": "goes",
            "are": "is", "were": "was"}
    if base in _irr:
        return _irr[base]
    if base.endswith(("s", "sh", "ch", "x", "z", "o")):
        return base + "es"
    if base.endswith("y") and len(base) > 1 and base[-2] not in "aeiou":
        return base[:-1] + "ies"
    return base + "s"


def _to_vbp(vbz: str) -> str:
    _irr = {"is": "are", "was": "were", "has": "have", "does": "do", "goes": "go"}
    if vbz in _irr:
        return _irr[vbz]
    if vbz.endswith("ies"):
        return vbz[:-3] + "y"
    if vbz.endswith("es"):
        return vbz[:-2]
    if vbz.endswith("s"):
        return vbz[:-1]
    return vbz
