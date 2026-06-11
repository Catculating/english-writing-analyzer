"""
Sentence Structure Analysis Module

Uses spaCy dependency-parse information to detect structural problems:
    - Sentence fragments (missing subject or main verb)
    - Run-on sentences (multiple independent clauses without punctuation)
    - Missing subjects
    - Missing verbs
    - Incorrect clause ordering (limited heuristic detection)
"""

from typing import List, Dict
import logging

from .models import StructureIssue

logger = logging.getLogger(__name__)

# Maximum recommended words per sentence before flagging as run-on
RUN_ON_WORD_THRESHOLD = 50
# Minimum words to consider a sentence potentially fragmented
FRAGMENT_MIN_WORDS = 3


class SentenceStructureAnalyzer:
    """
    Analyses sentence structure using spaCy dependency parses.
    """

    def __init__(self):
        pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyse(
        self,
        sentences: List[str],
        doc_tokens: List[List[Dict]],
    ) -> List[StructureIssue]:
        """
        Run all structure checks.

        Args:
            sentences:   Plain-text sentences.
            doc_tokens:  Token dicts grouped by sentence.

        Returns:
            List of StructureIssue objects.
        """
        issues: List[StructureIssue] = []

        for sent_idx, (sentence, tokens) in enumerate(zip(sentences, doc_tokens)):
            # Skip very short inputs (greetings, titles)
            word_tokens = [t for t in tokens if t["is_alpha"]]
            if len(word_tokens) < FRAGMENT_MIN_WORDS:
                continue

            issues.extend(self._check_missing_subject(sent_idx, sentence, tokens))
            issues.extend(self._check_missing_verb(sent_idx, sentence, tokens))
            issues.extend(self._check_run_on(sent_idx, sentence, tokens))
            issues.extend(self._check_fragment(sent_idx, sentence, tokens))

        return issues

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def _check_missing_subject(
        self, sent_idx: int, sentence: str, tokens: List[Dict]
    ) -> List[StructureIssue]:
        """Flag sentences whose ROOT verb has no subject dependent."""
        issues = []
        root_verbs = [t for t in tokens if t["dep"] == "ROOT" and t["pos"] == "VERB"]

        for root in root_verbs:
            has_subject = any(
                t["dep"] in ("nsubj", "nsubjpass", "expl")
                and t["head"] == root["text"]
                for t in tokens
            )
            if not has_subject:
                # Allow imperative sentences starting with a verb
                first_alpha = next(
                    (t for t in tokens if t["is_alpha"]), None
                )
                if first_alpha and first_alpha["pos"] == "VERB":
                    continue  # likely imperative

                issues.append(
                    StructureIssue(
                        issue_type="missing_subject",
                        sentence=sentence,
                        sentence_index=sent_idx,
                        explanation=(
                            f'The main verb "{root["text"]}" appears to have no '
                            f"subject. Check that the sentence has a clear subject."
                        ),
                    )
                )
        return issues

    def _check_missing_verb(
        self, sent_idx: int, sentence: str, tokens: List[Dict]
    ) -> List[StructureIssue]:
        """Flag sentences that contain no finite verb."""
        has_verb = any(
            t["pos"] in ("VERB", "AUX") and t["dep"] != "amod"
            for t in tokens
        )
        if not has_verb:
            return [
                StructureIssue(
                    issue_type="missing_verb",
                    sentence=sentence,
                    sentence_index=sent_idx,
                    explanation=(
                        "The sentence appears to have no main verb. "
                        "A complete sentence requires at least a subject and a verb."
                    ),
                )
            ]
        return []

    def _check_run_on(
        self, sent_idx: int, sentence: str, tokens: List[Dict]
    ) -> List[StructureIssue]:
        """Flag excessively long sentences or those with multiple ROOT verbs."""
        issues = []

        # 1. Excessive word count heuristic
        word_count = sum(1 for t in tokens if t["is_alpha"])
        if word_count > RUN_ON_WORD_THRESHOLD:
            issues.append(
                StructureIssue(
                    issue_type="run_on",
                    sentence=sentence,
                    sentence_index=sent_idx,
                    explanation=(
                        f"This sentence is {word_count} words long, which may make "
                        f"it difficult to read. Consider splitting it into shorter sentences."
                    ),
                )
            )
            return issues  # don't double-flag

        # 2. Multiple independent clauses joined without proper punctuation/conjunction
        root_verbs = [t for t in tokens if t["dep"] == "ROOT" and t["pos"] == "VERB"]
        independent_clauses = [
            t for t in tokens
            if t["dep"] in ("parataxis",) and t["pos"] == "VERB"
        ]
        if len(root_verbs) + len(independent_clauses) > 2:
            issues.append(
                StructureIssue(
                    issue_type="run_on",
                    sentence=sentence,
                    sentence_index=sent_idx,
                    explanation=(
                        "The sentence appears to contain multiple independent clauses. "
                        "Consider separating them with a full stop, semicolon, or conjunction."
                    ),
                )
            )
        return issues

    def _check_fragment(
        self, sent_idx: int, sentence: str, tokens: List[Dict]
    ) -> List[StructureIssue]:
        """Flag likely fragments: dependent clauses or phrases presented as full sentences."""
        issues = []
        alpha_tokens = [t for t in tokens if t["is_alpha"]]

        if not alpha_tokens:
            return issues

        # Fragment indicator: sentence starts with a subordinating conjunction
        # and has no independent clause (no ROOT verb with a subject)
        first_token = alpha_tokens[0]
        subordinators = {
            "because", "although", "though", "since", "unless", "while",
            "whereas", "if", "when", "after", "before", "until", "even",
        }
        if first_token["text"].lower() in subordinators:
            root_verbs = [t for t in tokens if t["dep"] == "ROOT" and t["pos"] == "VERB"]
            has_root_subject = any(
                t["dep"] in ("nsubj", "nsubjpass")
                and t["head"] == rv["text"]
                for rv in root_verbs
                for t in tokens
            )
            if not has_root_subject:
                issues.append(
                    StructureIssue(
                        issue_type="fragment",
                        sentence=sentence,
                        sentence_index=sent_idx,
                        explanation=(
                            f'The sentence begins with the subordinating conjunction '
                            f'"{first_token["text"]}", suggesting it may be a dependent '
                            f"clause fragment rather than a complete sentence."
                        ),
                    )
                )
        return issues
