"""
Punctuation Analysis Module — New Module (Fix #10)

Detects:
  1. Comma splices (two independent clauses joined by comma only)
  2. Missing Oxford comma in lists of 3+ items
  3. Missing apostrophes in possessives and contractions
  4. Incorrect capitalisation (after sentence end, after 'I')
  5. Multiple spaces / spacing around punctuation
  6. Missing commas after introductory phrases
  7. Repeated punctuation errors
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# Common introductory words/phrases that should be followed by a comma
_INTRO_PHRASES = [
    r"however", r"therefore", r"furthermore", r"moreover", r"consequently",
    r"nevertheless", r"additionally", r"alternatively", r"accordingly",
    r"subsequently", r"meanwhile", r"otherwise", r"nonetheless",
    r"in addition", r"as a result", r"for example", r"for instance",
    r"in conclusion", r"in summary", r"on the other hand", r"in contrast",
    r"first of all", r"to begin with", r"in fact", r"of course",
    r"after all", r"in general", r"as a rule", r"by the way",
    r"on the contrary", r"in other words", r"that is to say",
]

_INTRO_RE = re.compile(
    r"^(" + "|".join(_INTRO_PHRASES) + r")(\s+)(?=[A-Za-z])",
    re.IGNORECASE,
)

# Contractions that are commonly written without apostrophe
_MISSING_APOSTROPHE_PATTERNS: List[Tuple[re.Pattern, str, str]] = [
    (re.compile(r"\bdidnt\b", re.I), "didn't", "Missing apostrophe in 'didnt'."),
    (re.compile(r"\bdont\b", re.I), "don't", "Missing apostrophe in 'dont'."),
    (re.compile(r"\bdoesnt\b", re.I), "doesn't", "Missing apostrophe in 'doesnt'."),
    (re.compile(r"\bwont\b", re.I), "won't", "Missing apostrophe in 'wont'."),
    (re.compile(r"\bcant\b", re.I), "can't", "Missing apostrophe in 'cant'."),
    (re.compile(r"\bcouldnt\b", re.I), "couldn't", "Missing apostrophe in 'couldnt'."),
    (re.compile(r"\bwouldnt\b", re.I), "wouldn't", "Missing apostrophe in 'wouldnt'."),
    (re.compile(r"\bshouldnt\b", re.I), "shouldn't", "Missing apostrophe in 'shouldnt'."),
    (re.compile(r"\bwasnt\b", re.I), "wasn't", "Missing apostrophe in 'wasnt'."),
    (re.compile(r"\bwerent\b", re.I), "weren't", "Missing apostrophe in 'werent'."),
    (re.compile(r"\bhavent\b", re.I), "haven't", "Missing apostrophe in 'havent'."),
    (re.compile(r"\bhasnt\b", re.I), "hasn't", "Missing apostrophe in 'hasnt'."),
    (re.compile(r"\bisnt\b", re.I), "isn't", "Missing apostrophe in 'isnt'."),
    (re.compile(r"\barent\b", re.I), "aren't", "Missing apostrophe in 'arent'."),
    (re.compile(r"\bim\b", re.I), "I'm", "Missing apostrophe — 'im' should be 'I'm'."),
    (re.compile(r"\bits\b(?=\s+\w)", re.I), "it's (or its)", "'its' vs 'it's': check intended meaning."),
    (re.compile(r"\bwere\b(?=\s+going|\s+meant|\s+supposed)", re.I), None, None),  # skip
    (re.compile(r"\btheyve\b", re.I), "they've", "Missing apostrophe in 'theyve'."),
    (re.compile(r"\btheyre\b", re.I), "they're", "Missing apostrophe in 'theyre'."),
    (re.compile(r"\byoure\b", re.I), "you're", "Missing apostrophe in 'youre'."),
    (re.compile(r"\bwere\b(?!\s+(going|meant|supposed|able|trying))", re.I), None, None),  # skip
]


@dataclass
class PunctuationIssue:
    sentence: str
    sentence_index: int
    issue_type: str
    incorrect_text: str
    suggestion: str
    explanation: str
    offset: int = -1
    rule_id: str = "PUNCTUATION"

    def to_dict(self) -> dict:
        return {
            "error_type": f"Punctuation ({self.issue_type})",
            "sentence": self.sentence,
            "sentence_index": self.sentence_index,
            "incorrect_text": self.incorrect_text,
            "suggestion": self.suggestion,
            "explanation": self.explanation,
            "offset": self.offset,
            "rule_id": self.rule_id,
        }


class PunctuationAnalyzer:
    """Detects common punctuation issues in English text."""

    def __init__(self):
        # Oxford comma list detector
        # Matches: "A, B and C" or "A, B or C" (without Oxford comma)
        self._list_re = re.compile(
            r"\b(\w[\w\s]*),\s+(\w[\w\s]*)\s+(?:and|or)\s+(\w[\w\s]*)\b"
        )
        # Comma splice: simple clause, simple clause
        # Heuristic: [word word word], [word word word] where both sides have verbs
        self._comma_splice_re = re.compile(
            r"([^,;.!?]{10,}),\s+([A-Z][^,;.!?]{5,})"
        )
        # Double/triple punctuation
        self._double_punct_re = re.compile(r"([.!?]){2,}|([,;:]){2,}")
        # Multiple spaces
        self._multi_space_re = re.compile(r" {2,}")
        # Space before punctuation
        self._space_before_punct_re = re.compile(r"\s+([,;:.!?])")
        # Introductory phrase without comma
        self._intro_re = _INTRO_RE

    def analyse(
        self,
        sentences: List[str],
        doc_tokens: Optional[List[List[Dict]]] = None,
    ) -> List[PunctuationIssue]:
        issues: List[PunctuationIssue] = []
        full_text = " ".join(sentences)

        for idx, sentence in enumerate(sentences):
            issues.extend(self._check_missing_apostrophes(idx, sentence))
            issues.extend(self._check_oxford_comma(idx, sentence))
            issues.extend(self._check_intro_comma(idx, sentence))
            issues.extend(self._check_double_punctuation(idx, sentence))
            issues.extend(self._check_spacing(idx, sentence))
            if doc_tokens and idx < len(doc_tokens):
                issues.extend(self._check_comma_splice(idx, sentence, doc_tokens[idx]))
            issues.extend(self._check_capitalisation(idx, sentence))

        return issues

    def _check_missing_apostrophes(self, sent_idx, sentence):
        issues = []
        for pattern, correction, explanation in _MISSING_APOSTROPHE_PATTERNS:
            if correction is None:  # skip entries
                continue
            m = pattern.search(sentence)
            if m:
                issues.append(PunctuationIssue(
                    sentence=sentence, sentence_index=sent_idx,
                    issue_type="Missing Apostrophe",
                    incorrect_text=m.group(0),
                    suggestion=correction,
                    explanation=explanation,
                    offset=m.start(),
                    rule_id="PUNCT_MISSING_APOSTROPHE",
                ))
        return issues

    def _check_oxford_comma(self, sent_idx, sentence):
        """Fix #7: Insert comma before 'and'/'or' in 3-item list."""
        issues = []
        # Match: word/phrase, word/phrase and word/phrase  (no Oxford comma yet)
        # Use a tighter pattern: each element is 1-4 word tokens (no embedded commas)
        # Fix #7/#8: Tighter noun-list pattern.
        # Items A, B, C must each be 1-3 words to avoid matching clause constructions.
        # Preceding verb context excluded so we don't eat "I bought" into item A.
        pattern = re.compile(
            r"(?<![,])\b([\w-]+(?:\s+[\w-]+){0,2}),\s+"  # item A (1-3 words),
            r"([\w-]+(?:\s+[\w-]+){0,2})\s+"               # item B (1-3 words)
            r"(and|or)\s+"                                      # conjunction
            r"([\w-]+(?:\s+[\w-]+){0,2})\b",                # item C (1-3 words)
            re.IGNORECASE,
        )
        m = pattern.search(sentence)
        if m:
            a = m.group(1).strip()
            b = m.group(2).strip()
            conj = m.group(3).strip()
            c = m.group(4).strip()
            # Skip if already has Oxford comma (", and")
            if re.search(r",\s+and\b|,\s+or\b", sentence[:m.end()], re.IGNORECASE):
                return issues
            # Fix #7: Correct transformation — only insert comma before conjunction
            original_span = m.group(0)
            corrected = f"{a}, {b}, {conj} {c}"
            issues.append(PunctuationIssue(
                sentence=sentence, sentence_index=sent_idx,
                issue_type="Missing Oxford Comma",
                incorrect_text=original_span,
                suggestion=corrected,
                explanation=(
                    f'"{a}, {b} {conj} {c}" → "{a}, {b}, {conj} {c}" '
                    f"(Oxford comma before \"{conj}\")."
                ),
                offset=m.start(),
                rule_id="PUNCT_OXFORD_COMMA",
            ))
        return issues

    def _check_intro_comma(self, sent_idx, sentence):
        issues = []
        m = self._intro_re.match(sentence.strip())
        if m:
            phrase = m.group(1)
            suggested = sentence.replace(phrase, phrase + ",", 1)
            issues.append(PunctuationIssue(
                sentence=sentence, sentence_index=sent_idx,
                issue_type="Missing Comma after Introductory Phrase",
                incorrect_text=phrase,
                suggestion=suggested,
                explanation=(
                    f'Add a comma after the introductory phrase "{phrase}": '
                    f'"{phrase}, ..."'
                ),
                offset=0,
                rule_id="PUNCT_INTRO_COMMA",
            ))
        return issues

    def _check_double_punctuation(self, sent_idx, sentence):
        issues = []
        for m in self._double_punct_re.finditer(sentence):
            issues.append(PunctuationIssue(
                sentence=sentence, sentence_index=sent_idx,
                issue_type="Repeated Punctuation",
                incorrect_text=m.group(0),
                suggestion=m.group(0)[0],
                explanation=f'Repeated punctuation "{m.group(0)}". Use a single mark.',
                offset=m.start(),
                rule_id="PUNCT_DOUBLE",
            ))
        return issues

    def _check_spacing(self, sent_idx, sentence):
        issues = []
        for m in self._space_before_punct_re.finditer(sentence):
            issues.append(PunctuationIssue(
                sentence=sentence, sentence_index=sent_idx,
                issue_type="Space Before Punctuation",
                incorrect_text=m.group(0),
                suggestion=m.group(1),
                explanation=f'Remove the space before "{m.group(1)}". Punctuation should follow the word directly.',
                offset=m.start(),
                rule_id="PUNCT_SPACE_BEFORE",
            ))
        for m in self._multi_space_re.finditer(sentence):
            issues.append(PunctuationIssue(
                sentence=sentence, sentence_index=sent_idx,
                issue_type="Multiple Spaces",
                incorrect_text=m.group(0),
                suggestion=" ",
                explanation="Use a single space between words.",
                offset=m.start(),
                rule_id="PUNCT_DOUBLE_SPACE",
            ))
        return issues

    def _check_comma_splice(self, sent_idx, sentence, tokens):
        """Fix #8: Both clauses must contain subject+verb before flagging comma splice."""
        issues = []
        parts = sentence.split(",")
        if len(parts) < 2:
            return issues
        p1, p2 = parts[0].strip(), ",".join(parts[1:]).strip()
        # Minimum length guard
        if len(p1.split()) < 3 or len(p2.split()) < 3:
            return issues
        # Fix #8: p2 must not start with a subordinating conjunction
        first_word = p2.split()[0].lower() if p2.split() else ""
        if first_word in ("and", "but", "or", "yet", "so", "for", "nor",
                          "which", "who", "that", "because", "although",
                          "while", "since", "if", "when", "where", "though",
                          "however", "therefore", "thus"):
            return issues
        # Fix #8: require BOTH sides to have a verb AND a subject-like token
        def has_subj_verb(text, toks):
            words_in = set(text.lower().split())
            has_verb = any(t["pos"] in ("VERB", "AUX") and t["text"].lower() in words_in
                           for t in toks)
            has_subj = any(t["dep"] in ("nsubj", "nsubjpass", "expl")
                           and t["text"].lower() in words_in
                           for t in toks)
            return has_verb and has_subj
        if has_subj_verb(p1, tokens) and has_subj_verb(p2, tokens):
            comma_offset = sentence.find(",")
            issues.append(PunctuationIssue(
                sentence=sentence, sentence_index=sent_idx,
                issue_type="Comma Splice",
                incorrect_text=sentence[max(0,comma_offset-5):comma_offset+5],
                suggestion=f'"{p1}. {p2[0].upper()+p2[1:]}" or "{p1}; {p2}"',
                explanation=(
                    "A comma splice joins two independent clauses with only a comma. "
                    "Use a period, semicolon, or add a conjunction."
                ),
                offset=comma_offset,
                rule_id="PUNCT_COMMA_SPLICE",
            ))
        return issues

    def _check_capitalisation(self, sent_idx, sentence):
        """
        Fix #7: Flag the full starting word, not just the first character.
        e.g. "but when I reached..." → suggest "But when I reached..."
        """
        issues = []
        # Lowercase "i" as standalone pronoun (not part of a contraction)
        for m in re.finditer(r"(?<![a-zA-Z])\bi\b(?![a-zA-Z'\u2019])", sentence):
            if m.start() > 0:
                issues.append(PunctuationIssue(
                    sentence=sentence, sentence_index=sent_idx,
                    issue_type="Incorrect Capitalisation",
                    incorrect_text="i",
                    suggestion="I",
                    explanation='The pronoun "I" should always be capitalised.',
                    offset=m.start(),
                    rule_id="PUNCT_LOWERCASE_I",
                ))
        # Fix #7: Sentence not starting with capital — show full first word
        stripped = sentence.lstrip()
        if stripped and stripped[0].islower():
            # Extract the full first word
            first_word_m = re.match(r"[a-z]+", stripped)
            first_word = first_word_m.group(0) if first_word_m else stripped[0]
            corrected_word = first_word[0].upper() + first_word[1:]
            issues.append(PunctuationIssue(
                sentence=sentence, sentence_index=sent_idx,
                issue_type="Incorrect Capitalisation",
                incorrect_text=first_word,
                suggestion=corrected_word,
                explanation=(
                    f'Sentences should begin with a capital letter. '
                    f'Change "{first_word}" to "{corrected_word}".'
                ),
                offset=len(sentence) - len(stripped),
                rule_id="PUNCT_SENTENCE_START",
            ))
        return issues
