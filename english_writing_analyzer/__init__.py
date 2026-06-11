"""
english_writing_analyzer v2
============================
NLP-based English writing analysis with 17 analysis stages.
"""

from .pipeline import AnalysisPipeline
from .models import (
    AnalysisReport, SpellingIssue, GrammarIssue, VocabularyIssue,
    StructureIssue, FluencyIssue, ReadabilityReport, CorrectedSentence,
    SubjectVerbIssue, DoubleNegativeIssue, PassiveVoiceIssue,
    ComplexityIssue, CoherenceIssue,
    RedundancyIssue, PunctuationIssue, LexicalDiversityReport, WritingSummary,
)

__version__ = "2.0.0"
__all__ = [
    "AnalysisPipeline",
    "AnalysisReport", "SpellingIssue", "GrammarIssue", "VocabularyIssue",
    "StructureIssue", "FluencyIssue", "ReadabilityReport", "CorrectedSentence",
    "SubjectVerbIssue", "DoubleNegativeIssue", "PassiveVoiceIssue",
    "ComplexityIssue", "CoherenceIssue",
    "RedundancyIssue", "PunctuationIssue", "LexicalDiversityReport", "WritingSummary",
]
