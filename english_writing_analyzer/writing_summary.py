"""
Overall Writing Feedback Summary Generator — New Module (Fix #13)

Generates a concise human-readable summary of the main issues found across
all analysis modules, along with prioritised recommendations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Optional, TYPE_CHECKING
import logging

if TYPE_CHECKING:
    from .models import AnalysisReport

logger = logging.getLogger(__name__)


@dataclass
class WritingSummary:
    overall_score: str          # Excellent / Good / Fair / Needs Work / Poor
    main_issues: List[str]      # Top issue categories found
    recommendations: List[str]  # Actionable advice
    strengths: List[str]        # What the writer did well
    issue_breakdown: Dict[str, int]  # category → count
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

    def to_display_lines(self) -> List[str]:
        """Fix #16: Prominent summary matching the requested format."""
        W = 70
        lines = [
            "",
            "=" * W,
            "  OVERALL WRITING SUMMARY",
            "=" * W,
            "",
        ]

        # Proficiency score block
        if self.proficiency_score > 0:
            lines.append(f"  Overall Proficiency : {self.proficiency_score:.0f} / 100")
            lines.append(f"  Level               : {self.proficiency_level}")
            lines.append("")
            if self.proficiency_breakdown:
                lines.append("  Score Breakdown:")
                for cat, score in self.proficiency_breakdown.items():
                    bar = '#' * int(score / 5)  # 1 bar per 5 points
                    lines.append(f"    {cat:<22} {score:5.1f}/100  {bar}")
                lines.append("")

        lines.append(f"  Overall Assessment : {self.overall_score}")

        if self.main_issues:
            lines.append("")
            lines.append("  Main Issues Detected:")
            for issue in self.main_issues:
                lines.append(f"    - {issue}")

        if self.strengths:
            lines.append("")
            lines.append("  Strengths:")
            for s in self.strengths:
                lines.append(f"    * {s}")

        if self.recommendations:
            lines.append("")
            lines.append("  Recommendation:")
            for rec in self.recommendations:
                lines.append(f"    -> {rec}")

        if self.issue_breakdown:
            lines.append("")
            lines.append("  Issue Breakdown:")
            for category, count in sorted(self.issue_breakdown.items(), key=lambda x: -x[1]):
                if count > 0:
                    bar = "#" * min(count, 20)
                    lines.append(f"    {category:<35} {count:>3}  {bar}")

        lines.append("")
        lines.append("=" * W)
        return lines


class WritingSummaryGenerator:
    """Analyses a completed AnalysisReport and produces a structured summary."""

    def __init__(self, proficiency_weights: Optional[Dict[str, float]] = None):
        self._weights = self._normalize_weights(proficiency_weights)

    def generate(self, report: "AnalysisReport") -> WritingSummary:
        breakdown = self._build_breakdown(report)
        total = sum(breakdown.values())
        main_issues = self._identify_main_issues(report, breakdown)
        recommendations = self._build_recommendations(report, breakdown)
        strengths = self._identify_strengths(report, breakdown)
        overall = self._overall_score(total, report)

        prof_score, prof_level, prof_breakdown = self._compute_proficiency(report, breakdown)

        # Use proficiency-based label instead of issue-count label
        overall = self._assessment_label(prof_score)

        return WritingSummary(
            overall_score=overall,
            main_issues=main_issues,
            recommendations=recommendations,
            strengths=strengths,
            issue_breakdown=breakdown,
            proficiency_score=prof_score,
            proficiency_level=prof_level,
            proficiency_breakdown=prof_breakdown,
        )

    # ── Breakdown ─────────────────────────────────────────────────────────────

    def _build_breakdown(self, report: "AnalysisReport") -> Dict[str, int]:
        style_issues = [i for i in report.grammar_issues if self._is_style_issue(i)]
        grammar_issues = [i for i in report.grammar_issues if not self._is_style_issue(i)]
        bd: Dict[str, int] = {
            "Spelling":                  len(report.spelling_issues),
            "Grammar":                   len(grammar_issues),
            "Style Suggestions":         len(style_issues),
            "Subject-Verb Agreement":    len(getattr(report, "subject_verb_issues", [])),
            "Vocabulary":                len(report.vocabulary_issues),
            "Sentence Structure":        len(report.structure_issues),
            "Redundancy / Wordiness":    len(getattr(report, "redundancy_issues", [])),
            "Double Negatives":          len(getattr(report, "double_negative_issues", [])),
            "Passive Voice":             len(getattr(report, "passive_voice_issues", [])),
            "Sentence Complexity":       len(getattr(report, "complexity_issues", [])),
            "Punctuation":               len(getattr(report, "punctuation_issues", [])),
            "Coherence / Transitions":   len(getattr(report, "coherence_issues", [])),
            "Fluency":                   len(report.fluency_issues),
        }
        return {k: v for k, v in bd.items()}  # keep all, even zeros

    @staticmethod
    def _is_style_issue(issue) -> bool:
        et = getattr(issue, "error_type", "").lower()
        return any(
            key in et
            for key in (
                "style",
                "redundancy",
                "non-standard",
                "confused words",
                "informal",
            )
        )

    # ── Main issues ───────────────────────────────────────────────────────────

    def _identify_main_issues(self, report, breakdown) -> List[str]:
        issues = []

        if breakdown.get("Spelling", 0) > 0:
            issues.append(f"Spelling errors ({breakdown['Spelling']} found)")

        if breakdown.get("Grammar", 0) > 0:
            issues.append(f"Grammar errors ({breakdown['Grammar']} found)")

        if breakdown.get("Subject-Verb Agreement", 0) > 0:
            issues.append(f"Subject-verb agreement errors ({breakdown['Subject-Verb Agreement']} found)")

        if breakdown.get("Sentence Complexity", 0) > 0:
            issues.append("Very long or complex sentences")

        if breakdown.get("Redundancy / Wordiness", 0) > 0:
            issues.append(f"Redundant / wordy phrases ({breakdown['Redundancy / Wordiness']} found)")

        if breakdown.get("Double Negatives", 0) > 0:
            issues.append("Double negatives")

        if breakdown.get("Passive Voice", 0) > 0:
            issues.append(f"Passive voice overuse ({breakdown['Passive Voice']} instances)")

        if breakdown.get("Vocabulary", 0) > 2:
            issues.append("Vocabulary weakness or repetition")

        if breakdown.get("Coherence / Transitions", 0) > 1:
            issues.append("Weak or missing transition phrases")

        if breakdown.get("Punctuation", 0) > 0:
            issues.append(f"Punctuation issues ({breakdown['Punctuation']} found)")

        # Readability
        if report.readability:
            rd = report.readability
            if rd.flesch_reading_ease < 30:
                issues.append("Very low readability score (text is dense/complex)")
            elif rd.flesch_kincaid_grade > 14:
                issues.append(f"Text reads at university level (grade {rd.flesch_kincaid_grade:.1f})")

        return issues[:8]  # cap at 8 main issues

    # ── Recommendations ───────────────────────────────────────────────────────

    def _build_recommendations(self, report, breakdown) -> List[str]:
        recs = []

        if breakdown.get("Sentence Complexity", 0) > 0:
            recs.append("Break long sentences (>35 words) into shorter, focused ones.")

        if breakdown.get("Subject-Verb Agreement", 0) > 0 or breakdown.get("Grammar", 0) > 2:
            recs.append("Review subject-verb agreement and verb tense consistency.")

        if breakdown.get("Spelling", 0) > 0:
            recs.append("Use a spell-checker or proofread for spelling errors before submitting.")

        if breakdown.get("Passive Voice", 0) > 1:
            recs.append("Rewrite passive-voice sentences in active voice for clarity.")

        if breakdown.get("Redundancy / Wordiness", 0) > 0:
            recs.append("Remove redundant phrases (e.g. 'returned back' → 'returned').")

        if breakdown.get("Double Negatives", 0) > 0:
            recs.append("Rewrite double negatives using a single negation.")

        if breakdown.get("Vocabulary", 0) > 2:
            recs.append("Vary your vocabulary — replace repeated or weak words with stronger alternatives.")

        if breakdown.get("Coherence / Transitions", 0) > 1:
            recs.append("Improve text flow by using precise transition phrases between sentences.")

        if breakdown.get("Punctuation", 0) > 0:
            recs.append("Check punctuation: apostrophes, commas, and sentence capitalisation.")

        if report.readability and report.readability.avg_sentence_length > 25:
            recs.append(
                f"Average sentence length is {report.readability.avg_sentence_length:.0f} words — "
                f"aim for 15–20 words per sentence."
            )

        # Lexical diversity advice
        if hasattr(report, "lexical_diversity") and report.lexical_diversity:
            ld = report.lexical_diversity
            if ld.diversity_label in ("Limited", "Poor"):
                recs.append("Increase vocabulary diversity — many words are repeated frequently.")

        return recs[:7]

    # ── Strengths ─────────────────────────────────────────────────────────────

    def _identify_strengths(self, report, breakdown) -> List[str]:
        strengths = []

        if breakdown.get("Spelling", 0) == 0:
            strengths.append("No spelling errors detected.")

        if breakdown.get("Grammar", 0) == 0 and breakdown.get("Subject-Verb Agreement", 0) == 0:
            strengths.append("Grammar appears correct throughout.")

        if breakdown.get("Punctuation", 0) == 0:
            strengths.append("Punctuation is well handled.")

        if breakdown.get("Sentence Complexity", 0) == 0:
            strengths.append("Sentence length and complexity are appropriate.")

        if breakdown.get("Double Negatives", 0) == 0:
            strengths.append("No double negatives detected.")

        if report.readability:
            rd = report.readability
            if 60 <= rd.flesch_reading_ease <= 80:
                strengths.append(f"Good readability (Flesch score: {rd.flesch_reading_ease:.1f}).")
            if rd.avg_sentence_length <= 20:
                strengths.append("Sentence lengths are concise and reader-friendly.")

        if hasattr(report, "lexical_diversity") and report.lexical_diversity:
            ld = report.lexical_diversity
            if ld.diversity_label in ("Rich", "Good"):
                strengths.append(f"Vocabulary diversity is {ld.diversity_label.lower()}.")

        return strengths[:5]

    # ── Overall score ─────────────────────────────────────────────────────────

    # ── Proficiency scoring ────────────────────────────────────────────────

    def _compute_proficiency(
        self, report: "AnalysisReport", breakdown: Dict[str, int]
    ) -> tuple:
        """
        Compute an overall proficiency score (0–100) and CEFR level.

                Weights:
                    Configurable via proficiency_weights (normalized to sum to 1.0)
        """
        n_sents = max(len(report.sentences), 1)

        # --- Grammar sub-score (30%) ---
        grammar_errors = (
            breakdown.get("Grammar", 0)
            + breakdown.get("Subject-Verb Agreement", 0)
            + breakdown.get("Spelling", 0)
            + breakdown.get("Double Negatives", 0)
            + breakdown.get("Punctuation", 0)
        )
        # Penalise per sentence: softer curve to avoid underrating clean text
        grammar_score = max(0.0, 100 - (grammar_errors / n_sents) * 10 * n_sents ** 0.2)
        grammar_score = min(100.0, grammar_score)

        # --- Vocabulary sub-score (15%) ---
        vocab_errors = breakdown.get("Vocabulary", 0)
        vocab_base = 100.0
        if vocab_errors > 0:
            vocab_base -= vocab_errors * 10
        # Bonus for lexical diversity
        if report.lexical_diversity:
            richness = report.lexical_diversity.vocabulary_richness_score  # 0–100
            vocab_base = (vocab_base + richness) / 2
        vocab_score = max(0.0, min(100.0, vocab_base))

        # --- Coherence sub-score (15%) ---
        coherence_errors = breakdown.get("Coherence / Transitions", 0)
        coherence_score = max(0.0, 100 - (coherence_errors / n_sents) * 14 * n_sents ** 0.2)
        coherence_score = min(100.0, coherence_score)

        # --- Fluency sub-score (20%) — percentile-scaled perplexity ---
        PPL_MIN, PPL_MAX = 10.0, 500.0
        if report.avg_perplexity is not None:
            ppl = max(PPL_MIN, min(PPL_MAX, report.avg_perplexity))
            fluency_score = 100.0 * (PPL_MAX - ppl) / (PPL_MAX - PPL_MIN)
        else:
            # Fallback: use issue count if perplexity unavailable
            fluency_errors = breakdown.get("Fluency", 0)
            fluency_score = max(0.0, 100 - (fluency_errors / n_sents) * 25 * n_sents ** 0.3)
        fluency_score = min(fluency_score, 98.0)  # cap — no text is perfect
        fluency_score = max(0.0, fluency_score)

        # --- Complexity sub-score (15%) ---
        complexity_errors = (
            breakdown.get("Sentence Complexity", 0)
            + breakdown.get("Sentence Structure", 0)
            + breakdown.get("Redundancy / Wordiness", 0)
            + breakdown.get("Passive Voice", 0)
        )
        complexity_score = max(0.0, 100 - (complexity_errors / n_sents) * 9 * n_sents ** 0.2)
        complexity_score = min(100.0, complexity_score)

        # --- Readability sub-score (10%) — grade-distance from ideal ---
        readability_score = 50.0  # default when not available
        IDEAL_GRADE = 10.0
        if report.readability:
            grade = report.readability.flesch_kincaid_grade
            readability_score = 100.0 - abs(grade - IDEAL_GRADE) * 5.0
            readability_score = max(0.0, min(100.0, readability_score))

        # --- Weighted total ---
        w = self._weights
        prof_breakdown = {
            f"Grammar ({int(w['grammar'] * 100)}%)": grammar_score,
            f"Vocabulary ({int(w['vocabulary'] * 100)}%)": vocab_score,
            f"Coherence ({int(w['coherence'] * 100)}%)": coherence_score,
            f"Fluency ({int(w['fluency'] * 100)}%)": fluency_score,
            f"Complexity ({int(w['complexity'] * 100)}%)": complexity_score,
            f"Readability ({int(w['readability'] * 100)}%)": readability_score,
        }

        total = (
            grammar_score * w["grammar"]
            + vocab_score * w["vocabulary"]
            + coherence_score * w["coherence"]
            + fluency_score * w["fluency"]
            + complexity_score * w["complexity"]
            + readability_score * w["readability"]
        )

        level = self._cefr_level(total)
        return total, level, prof_breakdown

    @staticmethod
    def _cefr_level(score: float) -> str:
        """Map 0–100 proficiency score to a CEFR-style label."""
        if score >= 90:
            return "Advanced (C1–C2)"
        elif score >= 75:
            return "Upper-Intermediate (B2)"
        elif score >= 60:
            return "Intermediate (B1)"
        elif score >= 45:
            return "Pre-Intermediate (A2–B1)"
        elif score >= 30:
            return "Elementary (A2)"
        else:
            return "Beginner (A1)"

    @staticmethod
    def _overall_score(total_issues: int, report) -> str:
        """Placeholder — overwritten by proficiency-based label after scoring."""
        return ""

    @staticmethod
    def _assessment_label(score: float) -> str:
        """Map proficiency score (0-100) to a consistent assessment label."""
        if score >= 85:
            return "Advanced — excellent command of language."
        elif score >= 70:
            return "Good — minor errors, generally clear and effective."
        elif score >= 55:
            return "Intermediate — noticeable errors but communicative."
        elif score >= 40:
            return "Basic — frequent errors that hinder clarity."
        else:
            return "Poor — significant revision required."

    @staticmethod
    def _normalize_weights(weights: Optional[Dict[str, float]]) -> Dict[str, float]:
        defaults = {
            "grammar": 0.30,
            "vocabulary": 0.15,
            "coherence": 0.10,
            "fluency": 0.20,
            "complexity": 0.15,
            "readability": 0.10,
        }
        if not weights:
            return defaults

        merged = {**defaults}
        for key, value in weights.items():
            if key in merged and isinstance(value, (int, float)) and value >= 0:
                merged[key] = float(value)

        total = sum(merged.values())
        if total <= 0:
            return defaults

        return {k: v / total for k, v in merged.items()}
