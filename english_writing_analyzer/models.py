"""
Data models for the English Writing Analyzer — v2
All issue dataclasses plus AnalysisReport.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class SpellingIssue:
    misspelled_word: str
    suggestions: List[str]
    sentence_index: int
    char_offset: int

    def to_dict(self) -> dict:
        return {
            "error_type": "Spelling Error",
            "misspelled_word": self.misspelled_word,
            "suggestions": self.suggestions[:3],
            "sentence_index": self.sentence_index,
            "char_offset": self.char_offset,
            "explanation": (
                f'"{self.misspelled_word}" appears to be misspelled. '
                f'Did you mean: {", ".join(self.suggestions[:3])}?'
            ),
        }


@dataclass
class GrammarIssue:
    error_type: str
    incorrect_text: str
    suggestion: str
    explanation: str
    sentence_index: int
    offset: int
    length: int
    rule_id: str = ""

    def to_dict(self) -> dict:
        return {
            "error_type": self.error_type,
            "incorrect_text": self.incorrect_text,
            "suggestion": self.suggestion,
            "explanation": self.explanation,
            "sentence_index": self.sentence_index,
            "offset": self.offset,
            "rule_id": self.rule_id,
        }


@dataclass
class VocabularyIssue:
    word: str
    frequency: int
    alternatives: List[str]
    sentence_indices: List[int]
    issue_type: str
    pos_context: str = ""          # POS tag of the word in context

    def to_dict(self) -> dict:
        has_alts = bool(self.alternatives)
        return {
            "error_type": f"Vocabulary Issue ({self.issue_type.replace('_', ' ').title()})",
            "word": self.word,
            "frequency": self.frequency,
            "alternatives": self.alternatives,
            "sentence_indices": self.sentence_indices,
            "pos_context": self.pos_context,
            "explanation": (
                f'"{self.word}" is used {self.frequency} times. '
                + (f"Consider using: {', '.join(self.alternatives)}." if has_alts else "Consider varying the wording.")
                if self.issue_type == "repetition"
                else f'"{self.word}" is a weak or vague word. '
                + (f"Consider: {', '.join(self.alternatives)}." if has_alts else "Consider a more precise word.")
            ),
        }


@dataclass
class StructureIssue:
    issue_type: str
    sentence: str
    sentence_index: int
    explanation: str

    def to_dict(self) -> dict:
        return {
            "error_type": f"Sentence Structure ({self.issue_type.replace('_', ' ').title()})",
            "sentence": self.sentence,
            "sentence_index": self.sentence_index,
            "explanation": self.explanation,
        }


@dataclass
class FluencyIssue:
    sentence: str
    sentence_index: int
    perplexity: float
    explanation: str

    def to_dict(self) -> dict:
        return {
            "error_type": "Fluency / Naturalness Issue",
            "sentence": self.sentence,
            "sentence_index": self.sentence_index,
            "perplexity_score": round(self.perplexity, 2),
            "explanation": self.explanation,
        }


@dataclass
class ReadabilityReport:
    flesch_reading_ease: float
    flesch_kincaid_grade: float
    gunning_fog: float
    smog_index: float
    automated_readability_index: float
    avg_sentence_length: float
    avg_syllables_per_word: float
    reading_ease_label: str

    def to_dict(self) -> dict:
        return {
            "flesch_reading_ease": round(self.flesch_reading_ease, 2),
            "flesch_reading_ease_label": self.reading_ease_label,
            "flesch_kincaid_grade_level": round(self.flesch_kincaid_grade, 2),
            "gunning_fog_index": round(self.gunning_fog, 2),
            "smog_index": round(self.smog_index, 2),
            "automated_readability_index": round(self.automated_readability_index, 2),
            "avg_sentence_length_words": round(self.avg_sentence_length, 2),
            "avg_syllables_per_word": round(self.avg_syllables_per_word, 2),
        }


@dataclass
class CorrectedSentence:
    original: str
    corrected: str
    sentence_index: int

    def to_dict(self) -> dict:
        return {
            "sentence_index": self.sentence_index,
            "original": self.original,
            "corrected": self.corrected,
        }


# ── Feature 1: Subject-Verb Agreement ────────────────────────────────────────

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


# ── Feature 2: Double Negative ────────────────────────────────────────────────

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


# ── Feature 3: Passive Voice ──────────────────────────────────────────────────

@dataclass
class PassiveVoiceIssue:
    sentence: str
    sentence_index: int
    passive_phrase: str
    logical_subject: str
    agent: Optional[str]
    active_suggestion: str
    explanation: str
    rule_id: str = "PASSIVE_VOICE"

    def to_dict(self) -> dict:
        return {
            "error_type": "Passive Voice",
            "sentence": self.sentence,
            "sentence_index": self.sentence_index,
            "passive_phrase": self.passive_phrase,
            "grammatical_subject": self.logical_subject,
            "agent": self.agent or "(unknown)",
            "active_suggestion": self.active_suggestion,
            "explanation": self.explanation,
            "rule_id": self.rule_id,
        }


# ── Feature 4: Complexity ─────────────────────────────────────────────────────

@dataclass
class ComplexityIssue:
    sentence: str
    sentence_index: int
    word_count: int
    clause_count: int
    nesting_depth: int
    cc_count: int
    triggers: List[str]
    split_suggestion: str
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


# ── Feature 5: Coherence ──────────────────────────────────────────────────────

@dataclass
class CoherenceIssue:
    issue_type: str
    sentence_index: int
    sentence: str
    found_transition: Optional[str]
    alternatives: List[str]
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


# ── New v2: Redundancy ────────────────────────────────────────────────────────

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


# ── New v2: Punctuation ───────────────────────────────────────────────────────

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


# ── New Module: Indianism ─────────────────────────────────────────────────────

@dataclass
class IndianismIssue:
    sentence: str
    sentence_index: int
    indianism_phrase: str
    suggestion: str
    explanation: str

    def to_dict(self) -> dict:
        return {
            "error_type": "Indianism",
            "sentence": self.sentence,
            "sentence_index": self.sentence_index,
            "indianism_phrase": self.indianism_phrase,
            "suggestion": self.suggestion,
            "explanation": self.explanation,
        }



# ── New v2: Lexical Diversity ─────────────────────────────────────────────────

@dataclass
class LexicalDiversityReport:
    total_words: int
    unique_words: int
    # Fix #4: all bounded 0-1
    ttr: float                    # Type-Token Ratio: unique/total (0-1)
    mattr: float                  # Moving-average TTR (0-1)
    root_ttr_raw: float           # unique/sqrt(total) - raw, may exceed 1
    root_ttr_norm: float          # normalised root-TTR (0-1)
    content_words_total: int
    unique_content_words: int
    content_ttr: float            # content-word TTR (0-1)
    diversity_label: str
    top_repeated_words: List[Dict]
    rare_words: List[str]
    vocabulary_richness_score: float  # 0-100

    def to_dict(self) -> dict:
        return {
            "total_words": self.total_words,
            "unique_words": self.unique_words,
            "type_token_ratio": round(self.ttr, 4),           # 0-1
            "root_ttr": round(self.root_ttr_norm, 4),          # 0-1
            "moving_average_ttr": round(self.mattr, 4),        # 0-1
            "vocabulary_richness_score": round(self.vocabulary_richness_score, 1),
            "vocabulary_diversity": self.diversity_label,
            "top_repeated_words": self.top_repeated_words[:10],
            "hapax_legomena_count": len(self.rare_words),
        }


# ── New v2: Writing Summary ───────────────────────────────────────────────────

@dataclass
class WritingSummary:
    overall_score: str
    main_issues: List[str]
    recommendations: List[str]
    strengths: List[str]
    issue_breakdown: Dict[str, int]
    proficiency_score: float = 0.0       # 0–100
    proficiency_level: str = ""          # CEFR level label
    proficiency_breakdown: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "overall_assessment": self.overall_score,
            "main_issues": self.main_issues,
            "recommendations": self.recommendations,
            "strengths": self.strengths,
            "issue_breakdown": self.issue_breakdown,
            "proficiency_score": round(self.proficiency_score, 1),
            "proficiency_level": self.proficiency_level,
            "proficiency_breakdown": {
                k: round(v, 1) for k, v in self.proficiency_breakdown.items()
            },
        }


# ── Master report ─────────────────────────────────────────────────────────────

@dataclass
class AnalysisReport:
    input_text: str
    sentences: List[str]
    # Original features
    spelling_issues: List[SpellingIssue] = field(default_factory=list)
    grammar_issues: List[GrammarIssue] = field(default_factory=list)
    vocabulary_issues: List[VocabularyIssue] = field(default_factory=list)
    structure_issues: List[StructureIssue] = field(default_factory=list)
    fluency_issues: List[FluencyIssue] = field(default_factory=list)
    # v1.1 features
    subject_verb_issues: List[SubjectVerbIssue] = field(default_factory=list)
    double_negative_issues: List[DoubleNegativeIssue] = field(default_factory=list)
    passive_voice_issues: List[PassiveVoiceIssue] = field(default_factory=list)
    complexity_issues: List[ComplexityIssue] = field(default_factory=list)
    coherence_issues: List[CoherenceIssue] = field(default_factory=list)
    # v2 features
    redundancy_issues: List[RedundancyIssue] = field(default_factory=list)
    punctuation_issues: List[PunctuationIssue] = field(default_factory=list)
    indianism_issues: List[IndianismIssue] = field(default_factory=list)
    # Reports
    readability: Optional[ReadabilityReport] = None
    lexical_diversity: Optional[LexicalDiversityReport] = None
    writing_summary: Optional[WritingSummary] = None
    corrected_sentences: List[CorrectedSentence] = field(default_factory=list)
    avg_perplexity: Optional[float] = None
    total_issues: int = 0

    def to_dict(self) -> dict:
        all_issues = (
            [i.to_dict() for i in self.spelling_issues]
            + [i.to_dict() for i in self.grammar_issues]
            + [i.to_dict() for i in self.subject_verb_issues]
            + [i.to_dict() for i in self.vocabulary_issues]
            + [i.to_dict() for i in self.redundancy_issues]
            + [i.to_dict() for i in self.double_negative_issues]
            + [i.to_dict() for i in self.passive_voice_issues]
            + [i.to_dict() for i in self.structure_issues]
            + [i.to_dict() for i in self.complexity_issues]
            + [i.to_dict() for i in self.punctuation_issues]
            + [i.to_dict() for i in self.indianism_issues]
            + [i.to_dict() for i in self.coherence_issues]
            + [i.to_dict() for i in self.fluency_issues]
        )
        return {
            "input_text": self.input_text,
            "sentences": self.sentences,
            "total_issues_detected": self.total_issues,
            "detected_issues": all_issues,
            "corrected_sentences": [c.to_dict() for c in self.corrected_sentences],
            "readability_report": self.readability.to_dict() if self.readability else {},
            "lexical_diversity": self.lexical_diversity.to_dict() if self.lexical_diversity else {},
            "writing_summary": self.writing_summary.to_dict() if self.writing_summary else {},
        }
