"""
Readability Analysis Module

Computes standard readability metrics using the `textstat` library:
    - Flesch Reading Ease
    - Flesch-Kincaid Grade Level
    - Gunning Fog Index
    - SMOG Index
    - Automated Readability Index (ARI)

Also reports supplementary statistics:
    - Average sentence length (words)
    - Average syllables per word
"""

from typing import Optional
import logging

from .models import ReadabilityReport

logger = logging.getLogger(__name__)

# Flesch Reading Ease interpretation bands
FLESCH_BANDS = [
    (90, "Very Easy (5th grade)"),
    (80, "Easy (6th grade)"),
    (70, "Fairly Easy (7th grade)"),
    (60, "Standard (8th–9th grade)"),
    (50, "Fairly Difficult (10th–12th grade)"),
    (30, "Difficult (College level)"),
    (0,  "Very Confusing (Professional / Academic)"),
]


class ReadabilityAnalyzer:
    """
    Computes readability metrics for a body of text.
    """

    def __init__(self):
        try:
            import textstat
            self._ts = textstat
            logger.info("textstat loaded for readability analysis.")
        except ImportError:
            logger.warning(
                "textstat not installed. Readability analysis disabled. "
                "Run: pip install textstat"
            )
            self._ts = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def available(self) -> bool:
        return self._ts is not None

    def analyse(self, text: str) -> Optional[ReadabilityReport]:
        """
        Compute readability metrics for the given text.

        Args:
            text: Full input text (multi-sentence).

        Returns:
            ReadabilityReport or None if textstat is unavailable.
        """
        if not self.available:
            return None

        try:
            fre  = self._ts.flesch_reading_ease(text)
            fkgl = self._ts.flesch_kincaid_grade(text)
            gf   = self._ts.gunning_fog(text)
            smog = self._ts.smog_index(text)
            ari  = self._ts.automated_readability_index(text)
            asl  = self._ts.avg_sentence_length(text)
            aspw = self._ts.avg_syllables_per_word(text)

            return ReadabilityReport(
                flesch_reading_ease=fre,
                flesch_kincaid_grade=fkgl,
                gunning_fog=gf,
                smog_index=smog,
                automated_readability_index=ari,
                avg_sentence_length=asl,
                avg_syllables_per_word=aspw,
                reading_ease_label=self._fre_label(fre),
            )
        except Exception as exc:
            logger.warning(f"Readability computation failed: {exc}")
            return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _fre_label(score: float) -> str:
        for threshold, label in FLESCH_BANDS:
            if score >= threshold:
                return label
        return "Very Confusing"
